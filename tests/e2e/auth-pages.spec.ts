import { expect, test } from "@playwright/test";

const SHOTS = "tests/screenshots";
const PASSWORD = "hunter2-password";

function freshEmail(tag: string): string {
  return `${tag}-${Date.now()}-${Math.floor(Math.random() * 1e4)}@example.com`;
}

test("login page renders inside the auth card", async ({ page }) => {
  await page.goto("/login");
  await expect(page.getByTestId("auth-card")).toBeVisible();
  await expect(page.getByTestId("auth-brand")).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/task7-01-login-page.png` });
});

test("signup page renders inside the auth card", async ({ page }) => {
  await page.goto("/signup");
  await expect(page.getByTestId("auth-card")).toBeVisible();
  await page.screenshot({ path: `${SHOTS}/task7-02-signup-page.png` });
});

test("email format is validated before submitting", async ({ page }) => {
  await page.goto("/login");
  await page.getByTestId("login-email").fill("not-an-email");
  await page.getByTestId("login-password").fill(PASSWORD);
  await page.getByTestId("login-submit").click();

  await expect(page.getByTestId("login-error")).toContainText(/valid email/i);
  await expect(page).toHaveURL(/\/login$/);
  await page.screenshot({ path: `${SHOTS}/task7-03-invalid-email.png` });
});

test("short password is rejected client-side with a helpful message", async ({ page }) => {
  await page.goto("/signup");
  await page.getByTestId("signup-name").fill("Ada");
  await page.getByTestId("signup-email").fill(freshEmail("short"));
  await page.getByTestId("signup-password").fill("abc");
  await page.getByTestId("signup-submit").click();

  await expect(page.getByTestId("signup-error")).toContainText(/8 characters/i);
  await page.screenshot({ path: `${SHOTS}/task7-04-short-password.png` });
});

test("empty fields are blocked", async ({ page }) => {
  await page.goto("/login");
  await page.getByTestId("login-submit").click();
  await expect(page.getByTestId("login-error")).toBeVisible();
});

test("submit button is disabled while the request is in flight", async ({ page }) => {
  // Hold the response open so the in-flight state is observable.
  await page.route("**/api/auth/login", async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 1200));
    await route.continue();
  });

  await page.goto("/login");
  await page.getByTestId("login-email").fill("someone@example.com");
  await page.getByTestId("login-password").fill(PASSWORD);
  await page.getByTestId("login-submit").click();

  await expect(page.getByTestId("login-submit")).toBeDisabled();
  await page.screenshot({ path: `${SHOTS}/task7-05-submitting.png` });
});

test("password visibility can be toggled", async ({ page }) => {
  await page.goto("/login");
  const field = page.getByTestId("login-password");
  await field.fill(PASSWORD);
  await expect(field).toHaveAttribute("type", "password");

  await page.getByTestId("toggle-password").click();
  await expect(field).toHaveAttribute("type", "text");
});

test("server error for a duplicate email is shown inline", async ({ page }) => {
  const email = freshEmail("dupe-styled");
  await page.goto("/signup");
  await page.getByTestId("signup-name").fill("Ada");
  await page.getByTestId("signup-email").fill(email);
  await page.getByTestId("signup-password").fill(PASSWORD);
  await page.getByTestId("signup-submit").click();
  await expect(page.getByTestId("app-shell")).toBeVisible();

  await page.evaluate(() => localStorage.clear());
  await page.goto("/signup");
  await page.getByTestId("signup-name").fill("Impostor");
  await page.getByTestId("signup-email").fill(email);
  await page.getByTestId("signup-password").fill(PASSWORD);
  await page.getByTestId("signup-submit").click();

  await expect(page.getByTestId("signup-error")).toContainText(/already registered/i);
  await page.screenshot({ path: `${SHOTS}/task7-06-duplicate-email.png` });
});

test("auth pages link back to the landing page", async ({ page }) => {
  await page.goto("/login");
  await page.getByTestId("auth-brand").click();
  await expect(page).toHaveURL(/\/$/);
});

test("auth pages have no horizontal overflow on mobile", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  for (const path of ["/login", "/signup"]) {
    await page.goto(path);
    const overflows = await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth + 1
    );
    expect(overflows, `${path} overflows horizontally`).toBe(false);
  }
  await page.screenshot({ path: `${SHOTS}/task7-07-mobile-signup.png`, fullPage: true });
});

test("a throttled login says how long to wait and the form stays usable", async ({ page }) => {
  let throttled = true;
  let requests = 0;
  await page.route("**/api/auth/login", (route) => {
    requests += 1;
    return throttled
      ? route.fulfill({
          status: 429,
          headers: { "Retry-After": "1" },
          json: { detail: "Too many attempts. Try again in 1 s." },
        })
      : route.fulfill({ status: 401, json: { detail: "Incorrect email or password" } });
  });
  await page.goto("/login");
  await page.getByTestId("login-email").fill("ada@example.com");
  await page.getByTestId("login-password").fill(PASSWORD);
  await page.getByTestId("login-submit").click();
  await expect(page.getByTestId("login-error")).toContainText("Try again in 1 s.");
  await expect(page.getByTestId("login-email")).toHaveValue("ada@example.com");
  await expect(page.getByTestId("login-submit")).toBeEnabled();

  await page.waitForTimeout(1500); // past Retry-After: nothing is sent unless the user asks
  expect(requests).toBe(1);

  throttled = false;
  await page.getByTestId("login-submit").click();
  await expect(page.getByTestId("login-error")).toHaveText("Incorrect email or password");
  expect(requests).toBe(2);
});
