import { test, expect } from "@playwright/test";
import path from "node:path";
import fs from "node:fs";

const targetUrl = process.env.UAT_URL || "http://127.0.0.1:4173/";
const outDir = path.resolve(process.cwd(), "..", "docs", "uat");

test.beforeAll(() => {
  fs.mkdirSync(outDir, { recursive: true });
});

test("EgoVerse Grounding Lab full end-to-end acceptance suite", async ({ page }) => {
  const consoleErrors: string[] = [];
  const pageErrors: string[] = [];
  const failedRequests: string[] = [];

  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(msg.text());
  });
  page.on("pageerror", (err) => pageErrors.push(String(err)));
  page.on("response", (res) => {
    if (res.status() >= 400 && !res.url().includes("partners.mecka.ai")) {
      failedRequests.push(`${res.status()} ${res.url()}`);
    }
  });

  await page.setViewportSize({ width: 1440, height: 960 });
  await page.goto(targetUrl, { waitUntil: "networkidle" });

  // 1. Overview tab loads real corpus metrics & interactive velocity chart
  await expect(page.getByRole("heading", { name: "EgoVerse Grounding Lab" })).toBeVisible();
  await expect(page.getByText("493 episodes").first()).toBeVisible();
  await expect(page.getByText(/1\.3e-60/).first()).toBeVisible();
  await page.getByRole("button", { name: "1s", exact: true }).click();
  await expect(page.getByText(/92\.5%/).first()).toBeVisible();
  await page.screenshot({ path: path.join(outDir, "01-overview.png"), fullPage: false });

  // Filter table to mono and back
  const genSelect = page.locator("select").first();
  await genSelect.selectOption("mono");
  await expect(page.getByText(/144/).first()).toBeVisible();
  await genSelect.selectOption("all");

  // 2. Timeline Workbench tab: real skeleton frames, velocity curve, live boundary snapper preset
  await page.getByRole("button", { name: "Timeline Workbench" }).click();
  await expect(page.getByText(/69b92ded/).first()).toBeVisible();
  await page.waitForTimeout(400);
  const loadedImgs = await page.evaluate(() =>
    Array.from(document.querySelectorAll("img")).map((img) => ({
      src: img.getAttribute("src"),
      ok: img.complete && img.naturalWidth > 0,
    }))
  );
  expect(loadedImgs.length).toBeGreaterThan(0);
  expect(loadedImgs.every((i) => i.ok)).toBe(true);

  await page.getByRole("button", { name: "1s", exact: true }).click();
  await page.waitForTimeout(200);
  await page.screenshot({ path: path.join(outDir, "02-timeline-workbench.png"), fullPage: false });

  // Switch to false_no_action case 696ac826
  await page.getByRole("button", { name: /696ac826/i }).first().click();
  await expect(page.getByText(/NO ACTION/i).first()).toBeVisible();

  // 3. Adjudicator tab: real SigLIP scores, direction-blindness proof, live human relabeling
  await page.getByRole("button", { name: "Adjudicator" }).click();
  await expect(page.getByText(/Direction/i).first()).toBeVisible();
  await expect(page.getByText(/69b5685b/i).first()).toBeVisible();
  await expect(page.getByText(/696e88c5/i).first()).toBeVisible();
  // Flip first article's label to "Both wrong" to verify live override & Reset button
  const firstCard = page.locator("article").first();
  await firstCard.getByRole("button", { name: "Both wrong", exact: true }).click();
  await expect(page.getByRole("button", { name: /Edited \(1\)/i })).toBeVisible();
  await expect(page.getByRole("button", { name: /Reset/i }).first()).toBeVisible();
  await page.screenshot({ path: path.join(outDir, "03-adjudicator.png"), fullPage: false });
  await page.getByRole("button", { name: /Reset/i }).first().click();
  await expect(page.getByRole("button", { name: /Edited \(0\)/i })).toBeVisible();

  // 4. Verifier & Post-Train tab: 6-defect benchmark, threshold slider, GRPO weight sliders, DPO pairs
  await page.getByRole("button", { name: "Verifier & Post-Train" }).click();
  await expect(page.getByText(/0\.994/).first()).toBeVisible();
  await expect(page.getByText(/Wrong Object|wrong_object/i).first()).toBeVisible();
  await expect(page.getByRole("button", { name: /Download DPO JSONL/i })).toBeVisible();
  await page.screenshot({ path: path.join(outDir, "04-verifier-dpo.png"), fullPage: false });

  // 5. EOS Patch & Linter tab: live bug simulator, unified diff, 15/15 pytest, 10-rule linter
  await page.getByRole("button", { name: "EOS Patch & Linter" }).click();
  await expect(page.getByText(/ZarrActionExpertDataset/i).first()).toBeVisible();
  await expect(page.getByText(/15/).first()).toBeVisible();
  await page.getByRole("button", { name: /6a118f84/i }).first().click();
  await expect(page.getByText(/0\.0, 0\.0/i).first()).toBeVisible();
  await page.screenshot({ path: path.join(outDir, "05-eos-patch-linter.png"), fullPage: false });

  expect(consoleErrors).toEqual([]);
  expect(pageErrors).toEqual([]);
  expect(failedRequests).toEqual([]);
});
