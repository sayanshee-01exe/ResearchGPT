import { expect, test } from "@playwright/test";

const SHOTS = "tests/screenshots";
const PASSWORD = "hunter2-password";

async function signUp(page, tag: string) {
  const email = `${tag}-${Date.now()}-${Math.floor(Math.random() * 1e4)}@example.com`;
  await page.goto("/signup");
  await page.getByTestId("signup-name").fill("Sayan");
  await page.getByTestId("signup-email").fill(email);
  await page.getByTestId("signup-password").fill(PASSWORD);
  await page.getByTestId("signup-submit").click();
  await expect(page.getByTestId("app-shell")).toBeVisible();
}

/** Relative luminance (0 = black, 1 = white) of an "rgb(r, g, b)" string. */
function luminance(rgb: string): number {
  const [r, g, b] = (rgb.match(/\d+/g) ?? ["0", "0", "0"]).map(Number);
  return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
}

/**
 * The nav items animate with `transition-colors`, so sampling straight after a
 * theme toggle catches an interpolated colour. Wait for two identical readings
 * before trusting the values.
 */
async function readSidebarColors(page) {
  const sample = () =>
    page.evaluate(() => {
      const sidebar = document.querySelector('[data-testid="sidebar"]')!;
      const label = document.querySelector('[data-testid="nav-home"]')!;
      return {
        background: getComputedStyle(sidebar).backgroundColor,
        text: getComputedStyle(label).color,
      };
    });

  let previous = await sample();
  for (let i = 0; i < 20; i++) {
    await page.waitForTimeout(50);
    const current = await sample();
    if (current.text === previous.text && current.background === previous.background) {
      return current;
    }
    previous = current;
  }
  return previous;
}

// ── Theme ───────────────────────────────────────────────────────────────────

test("sidebar follows the light theme instead of staying dark", async ({ page }) => {
  await signUp(page, "theme-light");

  await page.getByTestId("account-row").click();
  await page.getByTestId("theme-toggle").click();

  await expect(page.locator("html")).not.toHaveClass(/dark/);
  const { background, text } = await readSidebarColors(page);

  expect(luminance(background), `sidebar bg ${background} should be light`).toBeGreaterThan(0.6);
  expect(luminance(text), `sidebar text ${text} should be dark`).toBeLessThan(0.5);
  await page.screenshot({ path: `${SHOTS}/task12-01-light-sidebar.png` });
});

test("sidebar text stays readable against the sidebar in both themes", async ({ page }) => {
  await signUp(page, "theme-contrast");

  for (const mode of ["dark", "light"] as const) {
    const isDark = await page.evaluate(() =>
      document.documentElement.classList.contains("dark")
    );
    if ((mode === "light") === isDark) {
      await page.getByTestId("account-row").click();
      await page.getByTestId("theme-toggle").click();
    }
    const { background, text } = await readSidebarColors(page);
    const gap = Math.abs(luminance(background) - luminance(text));
    expect(gap, `${mode}: bg ${background} vs text ${text} has too little contrast`).toBeGreaterThan(0.35);
  }
});

test("dark theme sidebar is still dark", async ({ page }) => {
  await signUp(page, "theme-dark");
  const { background } = await readSidebarColors(page);
  expect(luminance(background)).toBeLessThan(0.25);
  await page.screenshot({ path: `${SHOTS}/task12-02-dark-sidebar.png` });
});

// ── Upgrade card removal ────────────────────────────────────────────────────

test("no Pro trial or upgrade card is rendered", async ({ page }) => {
  await signUp(page, "no-upgrade");
  await expect(page.getByTestId("upgrade-card")).toHaveCount(0);
  await expect(page.getByText(/pro trial/i)).toHaveCount(0);
  await expect(page.getByText(/try pro free/i)).toHaveCount(0);
  await page.screenshot({ path: `${SHOTS}/task12-03-no-upgrade-card.png` });
});

// ── Microphone ──────────────────────────────────────────────────────────────

/**
 * Replaces the browser's speech engine with a controllable fake, so the test
 * can fire the exact event shape that was causing duplicated words.
 */
async function stubSpeech(page) {
  await page.addInitScript(() => {
    class FakeRecognition {
      continuous = false;
      interimResults = false;
      lang = "en-US";
      maxAlternatives = 1;
      onresult: ((e: any) => void) | null = null;
      onerror: (() => void) | null = null;
      onend: (() => void) | null = null;
      start() {
        (window as any).__recognition = this;
      }
      stop() {
        this.onend?.();
      }
    }
    // Chromium exposes BOTH names and the app prefers the standard one, so
    // stubbing only the webkit alias would leave the real engine in place.
    (window as any).webkitSpeechRecognition = FakeRecognition;
    (window as any).SpeechRecognition = FakeRecognition;

    // Emits a results list the way Chrome does: cumulative, with resultIndex
    // pointing at the first *new* entry.
    (window as any).__emit = (segments: string[], resultIndex: number) => {
      const results: any = { length: segments.length };
      segments.forEach((transcript, i) => {
        results[i] = { 0: { transcript }, length: 1, isFinal: true };
      });
      (window as any).__recognition.onresult({ results, resultIndex });
    };
  });
}

test("dictation does not repeat words when results arrive in several events", async ({ page }) => {
  await stubSpeech(page);
  await signUp(page, "mic-repeat");

  await page.getByTestId("mic-button").click();

  // Chrome delivers a cumulative results list; the second event repeats the
  // first segment and only appends a new one.
  await page.evaluate(() => (window as any).__emit(["hello world"], 0));
  await page.evaluate(() => (window as any).__emit(["hello world", " how are you"], 1));

  await expect(page.getByTestId("composer-input")).toHaveValue("hello world how are you");
  const value = await page.getByTestId("composer-input").inputValue();
  expect(value.match(/hello world/g) ?? [], "the first segment was committed twice").toHaveLength(1);
  await page.screenshot({ path: `${SHOTS}/task12-04-dictation.png` });
});

test("dictation appends after existing typed text without duplicating it", async ({ page }) => {
  await stubSpeech(page);
  await signUp(page, "mic-append");

  await page.getByTestId("composer-input").fill("summarize");
  await page.getByTestId("mic-button").click();
  await page.evaluate(() => (window as any).__emit(["the results section"], 0));

  await expect(page.getByTestId("composer-input")).toHaveValue("summarize the results section");
});

test("non-final results are ignored so partial words are not committed", async ({ page }) => {
  await stubSpeech(page);
  await signUp(page, "mic-interim");

  await page.getByTestId("mic-button").click();
  await page.evaluate(() => {
    const results: any = { length: 1, 0: { 0: { transcript: "hel" }, length: 1, isFinal: false } };
    (window as any).__recognition.onresult({ results, resultIndex: 0 });
  });

  await expect(page.getByTestId("composer-input")).toHaveValue("");
});

test("mic button reflects listening state and can be switched off", async ({ page }) => {
  await stubSpeech(page);
  await signUp(page, "mic-state");

  const mic = page.getByTestId("mic-button");
  await expect(mic).toHaveAttribute("data-active", "false");
  await mic.click();
  await expect(mic).toHaveAttribute("data-active", "true");
  await mic.click();
  await expect(mic).toHaveAttribute("data-active", "false");
});
