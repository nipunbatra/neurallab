import { expect, test, type Page } from '@playwright/test';

const stat = (page: Page, label: string) => page.locator('.transport .stat', { hasText: label }).locator('b, dd, .v').first();
const number = async (page: Page, label: string) => Number((await stat(page, label).innerText()).replace(/[,\s]/g, '').replace('−', '-'));

test('trains, pauses and steps with real numbers', async ({ page }) => {
  await page.goto('#/playground');
  await expect(stat(page, 'Training loss')).not.toHaveText('–');
  const start = await number(page, 'Training loss');
  await page.getByRole('button', { name: 'Train', exact: true }).click();
  await expect.poll(() => number(page, 'Epoch'), { timeout: 20000 }).toBeGreaterThan(30);
  await page.getByRole('button', { name: 'Pause' }).click();
  await page.waitForTimeout(300);
  const paused = await number(page, 'Epoch');
  expect(await number(page, 'Training loss')).toBeLessThan(start);
  await page.waitForTimeout(400);
  expect(await number(page, 'Epoch')).toBe(paused);
  await page.getByRole('button', { name: /Step one epoch/ }).click();
  await expect.poll(() => number(page, 'Epoch')).toBe(paused + 1);
  await page.getByRole('button', { name: /Reset weights/ }).click();
  await expect.poll(() => number(page, 'Epoch')).toBe(0);
  expect(await number(page, 'Training loss')).toBeCloseTo(start, 3);
});

test('a checkpoint brings back the exact numbers', async ({ page, isMobile }) => {
  test.skip(!!isMobile, 'same code path as on desktop');
  await page.goto('#/playground');
  await page.getByRole('radio', { name: 'Advanced' }).click();
  await expect(stat(page, 'Training loss')).not.toHaveText('–');
  for (let i = 0; i < 3; i++) await page.getByRole('button', { name: /Step one epoch/ }).click();
  await expect.poll(() => number(page, 'Epoch')).toBe(3);
  const loss = await stat(page, 'Training loss').innerText();
  await page.getByRole('button', { name: /Checkpoints/ }).click();
  await page.getByRole('button', { name: 'Save a checkpoint now' }).click();
  await expect(page.getByRole('button', { name: 'Restore' })).toBeVisible();
  await page.keyboard.press('Escape');
  for (let i = 0; i < 4; i++) await page.getByRole('button', { name: /Step one epoch/ }).click();
  await expect.poll(() => number(page, 'Epoch')).toBe(7);
  await page.getByRole('button', { name: /Checkpoints/ }).click();
  await page.getByRole('button', { name: 'Restore' }).click();
  await page.keyboard.press('Escape');
  await expect.poll(() => number(page, 'Epoch')).toBe(3);
  await expect(stat(page, 'Training loss')).toHaveText(loss);
});

test('a shared link rebuilds the experiment', async ({ page, context, isMobile }) => {
  test.skip(!!isMobile, 'same code path as on desktop');
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await page.goto('#/playground');
  await page.getByRole('radio', { name: /spirals/i }).click();
  await page.getByRole('spinbutton', { name: 'Learning rate' }).or(page.getByLabel('Learning rate').last()).first().fill('0.02');
  await page.keyboard.press('Enter');
  await page.getByRole('button', { name: 'Copy link' }).click();
  await expect(page.getByText(/Link copied/)).toBeVisible();
  const url = await page.evaluate(() => navigator.clipboard.readText());
  expect(url).toContain('#/playground?c=');
  const other = await context.newPage();
  await other.goto(url);
  await expect(other.getByRole('radio', { name: /spirals/i })).toBeChecked();
  await expect(stat(other, 'Training loss')).toHaveText(await stat(page, 'Training loss').innerText());
});

test('imports a CSV file and trains on it', async ({ page }) => {
  await page.goto('#/playground');
  const rows = Array.from({ length: 80 }, (_, i) => { const a = (i * 37 % 80) / 10 - 4; const b = (i * 53 % 80) / 10 - 4; return `${a},${b},${a + b > 0 ? 'high' : 'low'}`; });
  await page.getByRole('radio', { name: /CSV/i }).or(page.getByRole('button', { name: /CSV/i })).first().click();
  await page.locator('input[type=file]').setInputFiles({ name: 'mine.csv', mimeType: 'text/csv', buffer: Buffer.from(`width,height,size\n${rows.join('\n')}\n`) });
  await page.getByRole('button', { name: /Use this|Load|Import|Use/ }).last().click();
  await expect(page.getByText('width').first()).toBeVisible();
  await page.getByRole('button', { name: 'Train', exact: true }).click();
  await expect.poll(() => number(page, 'Epoch'), { timeout: 20000 }).toBeGreaterThan(5);
});

test('exports a script, a configuration and weights', async ({ page, isMobile }) => {
  test.skip(!!isMobile, 'same code path as on desktop');
  await page.goto('#/playground');
  await expect(stat(page, 'Training loss')).not.toHaveText('–');
  await page.getByRole('button', { name: 'Export' }).click();
  await expect(page.locator('dialog pre')).toContainText('import torch');
  for (const [tab, text] of [['Keras', 'import keras'], ['TypeScript', 'class Tensor'], ['Configuration', 'neurallab-config'], ['Weights', '"params"'], ['Metrics', 'train_loss']]) {
    await page.getByRole('tab', { name: tab }).click();
    await expect(page.locator('dialog pre')).toContainText(text);
  }
  const save = page.waitForEvent('download');
  await page.getByRole('button', { name: /Download metrics.csv/ }).click();
  expect((await save).suggestedFilename()).toBe('metrics.csv');
});
