import { expect, test } from '@playwright/test';

test('a lesson runs its experiment and reviews the prediction', async ({ page }) => {
  await page.goto('#/lessons?id=xor');
  await page.getByRole('radio', { name: /A linear model given the product/ }).check();
  await page.getByRole('button', { name: 'Run the experiment' }).first().click();
  await expect(page.getByText('You predicted this.')).toBeVisible({ timeout: 40000 });
  await page.getByRole('button', { name: 'All lessons' }).click();
  await expect(page.getByText('1 of 12 finished')).toBeVisible();
});

test('every numerical check passes in this browser', async ({ page }) => {
  await page.goto('#/verification');
  await expect(page.getByRole('heading', { name: /All \d+ checks passed/ })).toBeVisible({ timeout: 40000 });
});

test('a convolutional network trains, and the page names the engine it used', async ({ page, isMobile }) => {
  test.skip(!!isMobile, 'covered on desktop');
  await page.goto('#/cnn');
  await page.getByRole('button', { name: /^Train/ }).first().click();
  await expect(page.getByRole('button', { name: /^Pause/ }).first()).toBeVisible();
  const engine = page.locator('.engine-chip').first();
  await expect(engine).toContainText(/WebGPU|WebGL|WebAssembly|JavaScript/, { timeout: 40000 });
  // A software renderer must never be presented as a graphics processor.
  const renderer = await page.evaluate(() => {
    const g = document.createElement('canvas').getContext('webgl2');
    const e = g?.getExtension('WEBGL_debug_renderer_info');
    return g && e ? String(g.getParameter(e.UNMASKED_RENDERER_WEBGL)) : '';
  });
  if (/swiftshader|llvmpipe|software/i.test(renderer)) await expect(engine).not.toContainText(/WebGL on|WebGPU on/);
  await expect.poll(async () => (await page.locator('.transport').first().innerText()).match(/\d[\d,]*/)?.[0] ?? '0', { timeout: 40000 }).not.toBe('0');
});

test('a small language model learns from text in the browser', async ({ page, isMobile }) => {
  test.skip(!!isMobile, 'covered on desktop');
  await page.goto('#/transformer');
  await page.getByRole('button', { name: /^Train/ }).first().click();
  await page.waitForTimeout(4000);
  await page.getByRole('button', { name: /^Pause/ }).first().click();
  const bar = await page.locator('.transport').first().innerText();
  const step = Number(/Step\s*([\d,]+)/.exec(bar)?.[1].replaceAll(',', ''));
  expect(step, bar).toBeGreaterThan(10);
});
