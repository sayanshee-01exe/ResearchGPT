import { expect, test } from "@playwright/test";
import type { Page, Route } from "@playwright/test";

// Every API call is answered here, so no account and no data file is involved.
const TOKEN = "stored-token";
const reply = (status: number, body: unknown) => (route: Route) =>
  route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
const unavailable = reply(503, { code: "service_unavailable", message: "Please try again in a moment." });
const USER = { id: "u1", email: "ada@example.com", name: "Ada", created_at: "2026-01-01T00:00:00" };
const CHAT = { id: "s1", name: "Kept chat", created_at: "2026-01-01T00:00:00", is_named: true, user_id: "u1" };

/** Open /app with a stored token; returns the paths the app asked the API for. */
async function openApp(page: Page, me: (route: Route) => Promise<void>): Promise<string[]> {
  const asked: string[] = [];
  page.on("request", (r) => {
    const { pathname } = new URL(r.url());
    if (pathname.startsWith("/api/")) asked.push(pathname);
  });
  await page.route("**/api/**", unavailable);
  await page.route("**/api/auth/me", me);
  await page.goto("/login");
  await page.evaluate((t) => localStorage.setItem("papeer-token", t), TOKEN);
  await page.goto("/app");
  return asked;
}

const storedToken = (page: Page) => page.evaluate(() => localStorage.getItem("papeer-token"));

test("a 401 drops the token and sends the user to login", async ({ page }) => {
  await openApp(page, reply(401, { detail: "Invalid or expired token" }));
  await expect(page).toHaveURL(/\/login$/);
  expect(await storedToken(page)).toBeNull();
});

for (const [name, failure] of [
  ["a 503", unavailable],
  ["a 500", reply(500, "Internal Server Error")],
  ["a network failure", (route: Route) => route.abort()],
] as const) {
  test(`${name} keeps the token, opens nothing, and can be retried`, async ({ page }) => {
    const asked = await openApp(page, failure);
    await expect(page.getByTestId("service-unavailable")).toBeVisible();
    expect(await storedToken(page)).toBe(TOKEN);
    // A kept token is not a sign-in: no app, and nothing but the check itself was asked for.
    await expect(page.getByTestId("app-shell")).toHaveCount(0);
    expect(new Set(asked)).toEqual(new Set(["/api/auth/me"]));

    await page.route("**/api/auth/me", reply(200, USER));
    await page.route("**/api/sessions", reply(200, [CHAT]));
    await page.route("**/api/sessions/s1/messages", reply(200, []));
    await page.getByTestId("service-retry").click();
    await expect(page.getByTestId("app-shell")).toBeVisible();
  });
}

test("logging out while the service is unavailable drops the token", async ({ page }) => {
  await openApp(page, unavailable);
  await page.getByTestId("service-logout").click();
  await expect(page).toHaveURL(/\/login$/);
  expect(await storedToken(page)).toBeNull();
});

test("chats that cannot be loaded are reported, not shown as an empty list", async ({ page }) => {
  await openApp(page, reply(200, USER)); // signed in, but /api/sessions answers 503
  await expect(page.getByTestId("service-unavailable")).toBeVisible();
  await expect(page.getByTestId("app-shell")).toHaveCount(0);
  expect(await storedToken(page)).toBe(TOKEN);
});
