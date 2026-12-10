import { expect, test } from "@playwright/test";

const SHOTS = "tests/screenshots";

test.beforeEach(async ({ page }) => {
  await page.goto("/");
});

test("hero explains what Papeer is", async ({ page }) => {
  await expect(page.getByTestId("landing-hero")).toBeVisible();
  await expect(page.getByTestId("landing-hero")).toContainText(/research paper/i);
  await page.screenshot({ path: `${SHOTS}/task6-01-landing-hero.png` });
});

test("how it works shows three ordered steps", async ({ page }) => {
  const steps = page.getByTestId("how-it-works-step");
  await expect(steps).toHaveCount(3);
  await expect(steps.nth(0)).toContainText(/upload/i);
  await expect(steps.nth(1)).toContainText(/ask/i);
  await expect(steps.nth(2)).toContainText(/verify/i);
  await page.getByTestId("how-it-works").scrollIntoViewIfNeeded();
  await page.screenshot({ path: `${SHOTS}/task6-02-how-it-works.png` });
});

test("feature grid lists the product's capabilities", async ({ page }) => {
  const features = page.getByTestId("feature-card");
  await expect(features).toHaveCount(6);
  await expect(page.getByTestId("features")).toContainText(/claim verification/i);
  await expect(page.getByTestId("features")).toContainText(/btw/i);
  await page.getByTestId("features").scrollIntoViewIfNeeded();
  await page.screenshot({ path: `${SHOTS}/task6-03-features.png` });
});

test("primary CTA goes to signup", async ({ page }) => {
  await page.getByTestId("cta-signup").first().click();
  await expect(page).toHaveURL(/\/signup$/);
});

test("nav login link goes to login", async ({ page }) => {
  await page.getByTestId("nav-login").click();
  await expect(page).toHaveURL(/\/login$/);
});

test("renders without horizontal overflow on mobile", async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await page.goto("/");
  const overflows = await page.evaluate(
    () => document.documentElement.scrollWidth > document.documentElement.clientWidth + 1
  );
  expect(overflows).toBe(false);
  await page.screenshot({ path: `${SHOTS}/task6-04-mobile.png`, fullPage: true });
});

test("desktop full page renders", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await page.goto("/");
  await page.screenshot({ path: `${SHOTS}/task6-05-desktop-full.png`, fullPage: true });
  await expect(page.getByTestId("landing")).toBeVisible();
});

test.describe("light theme", () => {
  test.use({ colorScheme: "light" });

  test("light theme is still readable", async ({ page }) => {
    await page.goto("/");
    await expect(page.getByTestId("landing-hero")).toBeVisible();
    await page.screenshot({ path: `${SHOTS}/task6-06-light-theme.png` });
  });
});

test("a logged-in visitor gets a link into the app instead of signup", async ({ page }) => {
  await page.goto("/signup");
  await page.getByTestId("signup-name").fill("Ada");
  await page.getByTestId("signup-email").fill(`landing-${Date.now()}@example.com`);
  await page.getByTestId("signup-password").fill("hunter2-password");
  await page.getByTestId("signup-submit").click();
  await expect(page.getByTestId("app-shell")).toBeVisible();

  await page.goto("/");
  await expect(page.getByTestId("nav-open-app")).toBeVisible();
});
