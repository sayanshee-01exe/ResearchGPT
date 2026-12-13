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
