import { expect, test } from "@playwright/test";

const LONG_TITLE = "Attention Is All You Need: A Very Long Title That Must Be Truncated In The Chip";

const MARKDOWN = [
  "The model replaces recurrence with attention.",
  "",
  "### Method",
  "",
  "- **Self-attention**: every token attends to every other token.",
  "- **Positional encoding**: adds order information.",
  "",
  `[Source: ${LONG_TITLE}]`,
  "",
  "### Reading list",
  "",
  "1. *Neural Machine Translation by Jointly Learning to Align* - the first attention model.",
  "",
  "[Source: Made Up Paper (unverified)]",
  "",
  "Inline `code` and *italic* text.",
  "",
  "[bad link](javascript:alert(1)) and [good link](https://arxiv.org/abs/1706.03762)",
  "",
  "![tracker](https://evil.example/pixel.png)",
  "",
  "<b>raw html</b>",
].join("\n");

test.beforeEach(async ({ page }) => {
  await page.route("**/chat", async (route) => {
    const body =
      `data: ${JSON.stringify({ type: "token", content: MARKDOWN })}\n\n` +
      `data: ${JSON.stringify({ type: "done", answer: MARKDOWN, graph_state: {} })}\n\n`;
    await route.fulfill({ status: 200, headers: { "Content-Type": "text/event-stream" }, body });
  });

  await page.goto("/signup");
  await page.getByTestId("signup-name").fill("Chip");
  await page.getByTestId("signup-email").fill(`chip-${Date.now()}-${Math.floor(Math.random() * 1e4)}@example.com`);
  await page.getByTestId("signup-password").fill("hunter2-password");
  await page.getByTestId("signup-submit").click();
  await expect(page.getByTestId("app-shell")).toBeVisible();

  await page.getByTestId("composer-input").fill("what is the methodology?");
  await page.getByTestId("composer-send").click();
  await expect(page.locator(".prose-chat h3").first()).toBeVisible();
});

test("citations render as chips with the full title on hover", async ({ page }) => {
  const chips = page.locator(".prose-chat cite.source-chip");
  await expect(chips).toHaveCount(2);
  await expect(chips.first()).toHaveAttribute("title", `Source: ${LONG_TITLE}`);
  await expect(page.locator(".prose-chat")).not.toContainText("[Source:");

  // Truncated: the chip is narrower than its text.
  const overflow = await chips.first().evaluate((el) => el.scrollWidth > el.clientWidth);
  expect(overflow).toBe(true);

  const unverified = page.locator(".prose-chat cite.source-chip-unverified");
  await expect(unverified).toHaveText("Made Up Paper");
  await expect(unverified).toHaveAttribute("title", /Unverified source: Made Up Paper/);
});

test("inline code and italics look different", async ({ page }) => {
  const [code, em] = await Promise.all([
    page.locator(".prose-chat p code").first().evaluate((el) => getComputedStyle(el).fontFamily),
    page.locator(".prose-chat p em").first().evaluate((el) => getComputedStyle(el).fontFamily),
  ]);
  expect(code).not.toBe(em);
});

test("model output cannot add scripts, images or raw HTML", async ({ page }) => {
  const prose = page.locator(".prose-chat");
  await expect(prose.locator("img")).toHaveCount(0);
  await expect(prose.locator("b")).toHaveCount(0);
  await expect(prose.locator('a[href^="javascript"]')).toHaveCount(0);
  await expect(prose.getByText("bad link")).toBeVisible();

  const good = prose.locator('a[href="https://arxiv.org/abs/1706.03762"]');
  await expect(good).toHaveAttribute("rel", "noopener noreferrer");
  await expect(good).toHaveAttribute("target", "_blank");
});
