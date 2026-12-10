import { expect, test } from "@playwright/test";

const SHOTS = "tests/screenshots";

const MARKDOWN = [
  "## Research methodology",
  "",
  "The paper combines **three** ideas into a *hybrid* planning approach:",
  "",
  "- Decision-theoretic planning at the tactical scale",
  "  - Uses a `lookahead rollout` method",
  "  - Produces a high-level response strategy",
  "- LLM-based response generation",
  "- Digital twin verification",
  "",
  "### Steps",
  "",
  "1. Retrieve the relevant chunks",
  "2. Rank them",
  "   1. By similarity",
  "   2. By recency",
  "3. Generate the answer",
  "",
  "| Model | Accuracy |",
  "| --- | --- |",
  "| GQ-FSL | 91.2 |",
  "| Baseline | 84.7 |",
  "",
  "> Fine-tuning ran on 68,000 incidents.",
  "",
  "```python",
  "def answer(question):",
  "    return rag(question)",
  "```",
  "",
  "See [the paper](https://arxiv.org/abs/1706.03762) for details.",
].join("\n");

test.beforeEach(async ({ page }) => {
  await page.route("**/chat", async (route) => {
    const body =
      `data: ${JSON.stringify({ type: "token", content: MARKDOWN })}\n\n` +
      `data: ${JSON.stringify({ type: "done", answer: MARKDOWN, graph_state: {} })}\n\n`;
    await route.fulfill({ status: 200, headers: { "Content-Type": "text/event-stream" }, body });
  });

  await page.goto("/signup");
  await page.getByTestId("signup-name").fill("Sayan");
  await page.getByTestId("signup-email").fill(`fmt-${Date.now()}-${Math.floor(Math.random() * 1e4)}@example.com`);
  await page.getByTestId("signup-password").fill("hunter2-password");
  await page.getByTestId("signup-submit").click();
  await expect(page.getByTestId("app-shell")).toBeVisible();

  await page.getByTestId("composer-input").fill("summarise the methodology");
  await page.getByTestId("composer-send").click();
  await expect(page.locator(".prose-chat h2")).toBeVisible();
});

test("bulleted lists actually show bullets", async ({ page }) => {
  const marker = await page.evaluate(
    () => getComputedStyle(document.querySelector(".prose-chat ul")!).listStyleType
  );
  expect(marker).toBe("disc");
});

test("nested bullets use a different marker", async ({ page }) => {
  const marker = await page.evaluate(
    () => getComputedStyle(document.querySelector(".prose-chat ul ul")!).listStyleType
  );
  expect(marker).toBe("circle");
});

test("numbered lists actually show numbers", async ({ page }) => {
  const markers = await page.evaluate(() => ({
    outer: getComputedStyle(document.querySelector(".prose-chat ol")!).listStyleType,
    inner: getComputedStyle(document.querySelector(".prose-chat ol ol")!).listStyleType,
  }));
  expect(markers.outer).toBe("decimal");
  expect(markers.inner).toBe("lower-alpha");
});

test("headings are larger than body text", async ({ page }) => {
  const sizes = await page.evaluate(() => {
    const px = (s: string) => parseFloat(s);
    return {
      h2: px(getComputedStyle(document.querySelector(".prose-chat h2")!).fontSize),
      h3: px(getComputedStyle(document.querySelector(".prose-chat h3")!).fontSize),
      p: px(getComputedStyle(document.querySelector(".prose-chat p")!).fontSize),
    };
  });
  expect(sizes.h2).toBeGreaterThan(sizes.p);
  expect(sizes.h3).toBeGreaterThan(sizes.p);
  expect(sizes.h2).toBeGreaterThan(sizes.h3);
});

test("tables render with visible borders and a header", async ({ page }) => {
  await expect(page.locator(".prose-chat table")).toBeVisible();
  await expect(page.locator(".prose-chat th").first()).toContainText("Model");
  const border = await page.evaluate(
    () => getComputedStyle(document.querySelector(".prose-chat td")!).borderTopWidth
  );
  expect(parseFloat(border)).toBeGreaterThan(0);
});

test("a wide table scrolls instead of stretching the page", async ({ page }) => {
  await expect(page.locator(".prose-chat .table-scroll")).toHaveCount(1);
  const overflows = await page.evaluate(
    () => document.documentElement.scrollWidth > document.documentElement.clientWidth + 1
  );
  expect(overflows).toBe(false);
});

test("code blocks are styled and keep their whitespace", async ({ page }) => {
  const pre = page.locator(".prose-chat pre");
  await expect(pre).toBeVisible();
  await expect(pre).toContainText("def answer(question):");
  const whiteSpace = await page.evaluate(
    () => getComputedStyle(document.querySelector(".prose-chat pre code")!).whiteSpace
  );
  expect(whiteSpace).toBe("pre");
});

test("inline code, bold, quotes and links all render", async ({ page }) => {
  await expect(page.locator(".prose-chat li code").first()).toContainText("lookahead rollout");
  await expect(page.locator(".prose-chat strong").first()).toContainText("three");
  await expect(page.locator(".prose-chat blockquote")).toContainText("68,000 incidents");
  await expect(page.locator(".prose-chat a").first()).toHaveAttribute("target", "_blank");
});

test("the answer is not duplicated", async ({ page }) => {
  const occurrences = await page.evaluate(() => {
    const text = document.querySelector(".prose-chat")!.textContent ?? "";
    return text.split("Research methodology").length - 1;
  });
  expect(occurrences, "the answer body appears more than once").toBe(1);
});

test("formatted answer screenshot", async ({ page }) => {
  await page.screenshot({ path: `${SHOTS}/task16-01-formatted-answer.png`, fullPage: true });
});
