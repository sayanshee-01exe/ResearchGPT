import { expect, test } from "@playwright/test";

const SHOTS = "tests/screenshots";
const PASSWORD = "hunter2-password";

/** Unique per run so repeated E2E runs never collide on the email index. */
function freshEmail(tag: string): string {
  return `${tag}-${Date.now()}-${Math.floor(Math.random() * 1e4)}@example.com`;
}

async function signUp(page, email: string, name = "Ada") {
  await page.goto("/signup");
  await page.getByTestId("signup-name").fill(name);
  await page.getByTestId("signup-email").fill(email);
  await page.getByTestId("signup-password").fill(PASSWORD);
  await page.getByTestId("signup-submit").click();
}

test("unauthenticated visit to /app redirects to /login", async ({ page }) => {
  await page.goto("/app");
  await expect(page).toHaveURL(/\/login$/);
  await expect(page.getByTestId("login-page")).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/task5-01-redirect-to-login.png`, fullPage: true });
});

test("signup creates an account and lands on the app", async ({ page }) => {
  await page.goto("/signup");
  await page.screenshot({ path: `${SHOTS}/task5-02-signup-form.png`, fullPage: true });

  await signUp(page, freshEmail("signup"));

  await expect(page).toHaveURL(/\/app$/);
  await expect(page.getByTestId("app-shell")).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/task5-03-after-signup.png`, fullPage: true });
});

test("token persists across a reload", async ({ page }) => {
  await signUp(page, freshEmail("persist"));
  await expect(page.getByTestId("app-shell")).toBeVisible();

  await page.reload();
  await expect(page).toHaveURL(/\/app$/);
  await expect(page.getByTestId("app-shell")).toBeVisible();
  const token = await page.evaluate(() => localStorage.getItem("papeer-token"));
  expect(token).toBeTruthy();
});

test("existing user can log in", async ({ page }) => {
  const email = freshEmail("login");
  await signUp(page, email);
  await expect(page.getByTestId("app-shell")).toBeVisible();

  await page.evaluate(() => localStorage.clear());
  await page.goto("/login");
  await page.getByTestId("login-email").fill(email);
  await page.getByTestId("login-password").fill(PASSWORD);
  await page.getByTestId("login-submit").click();

  await expect(page).toHaveURL(/\/app$/);
  await page.screenshot({ path: `${SHOTS}/task5-04-after-login.png`, fullPage: true });
});

test("wrong password shows an inline error and stays on /login", async ({ page }) => {
  const email = freshEmail("badpass");
  await signUp(page, email);
  await page.evaluate(() => localStorage.clear());

  await page.goto("/login");
  await page.getByTestId("login-email").fill(email);
  await page.getByTestId("login-password").fill("definitely-wrong");
  await page.getByTestId("login-submit").click();

  await expect(page.getByTestId("login-error")).toBeVisible();
  await expect(page).toHaveURL(/\/login$/);
  await page.screenshot({ path: `${SHOTS}/task5-05-login-error.png`, fullPage: true });
});

test("duplicate signup surfaces the server error", async ({ page }) => {
  const email = freshEmail("dupe");
  await signUp(page, email);
  await expect(page.getByTestId("app-shell")).toBeVisible();
  await page.evaluate(() => localStorage.clear());

  await signUp(page, email);
  await expect(page.getByTestId("signup-error")).toContainText(/already/i);
});

test("a stale token is discarded and the user is sent to login", async ({ page }) => {
  await page.goto("/login");
  await page.evaluate(() => localStorage.setItem("papeer-token", "not-a-real-token"));

  await page.goto("/app");
  await expect(page).toHaveURL(/\/login$/);
  const token = await page.evaluate(() => localStorage.getItem("papeer-token"));
  expect(token).toBeNull();
});

test("sessions are isolated between two users", async ({ page }) => {
  const first = freshEmail("iso-a");
  await signUp(page, first, "Ada");
  await expect(page.getByTestId("app-shell")).toBeVisible();
  const firstSessions = await page.evaluate(async () => {
    const res = await fetch("/api/sessions", {
      headers: { Authorization: `Bearer ${localStorage.getItem("papeer-token")}` },
    });
    return res.json();
  });
  expect(firstSessions.length).toBeGreaterThan(0);

  await page.evaluate(() => localStorage.clear());
  await signUp(page, freshEmail("iso-b"), "Grace");
  await expect(page.getByTestId("app-shell")).toBeVisible();
  const secondSessions = await page.evaluate(async () => {
    const res = await fetch("/api/sessions", {
      headers: { Authorization: `Bearer ${localStorage.getItem("papeer-token")}` },
    });
    return res.json();
  });

  const firstIds = firstSessions.map((s) => s.id);
  for (const session of secondSessions) {
    expect(firstIds).not.toContain(session.id);
  }
});
