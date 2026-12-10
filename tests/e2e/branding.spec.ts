import { expect, test } from "@playwright/test";

const NEW_NAME = /ResearchGPT/;
const OLD_NAME = /Papeer/i;

test("the landing page is branded ResearchGPT", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("landing")).toContainText(NEW_NAME);
  await expect(page.getByTestId("landing")).not.toContainText(OLD_NAME);
});

test("the browser tab title uses the new name", async ({ page }) => {
  await page.goto("/");
  expect(await page.title()).toMatch(NEW_NAME);
  expect(await page.title()).not.toMatch(OLD_NAME);
});

test("the auth pages use the new name", async ({ page }) => {
  for (const path of ["/login", "/signup"]) {
    await page.goto(path);
    await expect(page.getByTestId("auth-brand")).toContainText(NEW_NAME);
    await expect(page.locator("body")).not.toContainText(OLD_NAME);
  }
});

test("the app shell uses the new name", async ({ page }) => {
  await page.goto("/signup");
  await page.getByTestId("signup-name").fill("Sayan");
  await page.getByTestId("signup-email").fill(`brand-${Date.now()}@example.com`);
  await page.getByTestId("signup-password").fill("hunter2-password");
  await page.getByTestId("signup-submit").click();

  await expect(page.getByTestId("app-shell")).toBeVisible();
  await expect(page.getByTestId("sidebar")).toContainText(NEW_NAME);
  await expect(page.getByTestId("sidebar")).not.toContainText(OLD_NAME);
});
