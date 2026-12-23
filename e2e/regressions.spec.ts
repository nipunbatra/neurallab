import { expect, test } from '@playwright/test';

test.skip(({ isMobile }) => !!isMobile, 'the same code runs on phones');

test('a reset Transformer forgets switches and results of the old one', async ({ page }) => {
  await page.goto('#/transformer');
  const step = page.getByRole('button', { name: 'Take five training steps' });
  for (let i = 0; i < 4; i++) await step.click();
  const head = page.getByRole('button', { name: 'Block 1, head 1', exact: true });
  await head.click();
  await expect(head).toHaveAttribute('aria-pressed', 'false');
  await page.getByRole('button', { name: 'Silence each head in turn' }).click();
  await page.getByRole('button', { name: 'Generate', exact: true }).click();
  await expect(page.getByText(/Rise in held-out loss from/)).toBeVisible();
  await expect(page.getByText(/Written by the weights at step 20, with one head silenced/)).toBeVisible();
  await page.getByRole('button', { name: 'Reset', exact: true }).click();
  await expect(head).toHaveAttribute('aria-pressed', 'true');
  await expect(page.getByText(/Rise in held-out loss from/)).toHaveCount(0);
  await expect(page.getByText(/Written by the weights/)).toHaveCount(0);
});

test('the test part of a series opens only on request', async ({ page }) => {
  await page.goto('#/sequences');
  await page.getByRole('slider', { name: 'Steps', exact: true }).press('Home');
  await page.getByRole('button', { name: 'Train', exact: true }).click();
  await expect(page.getByRole('cell', { name: /GRU, 16 units/ })).toBeVisible();
  const from = page.getByRole('slider', { name: 'Forecast starts at' });
  expect(Number(await from.getAttribute('max') ?? await from.getAttribute('aria-valuemax'))).toBeLessThanOrEqual(1020);
  await expect(page.getByText(/At step 50/)).toHaveCount(0);
  await page.getByRole('button', { name: 'Open the test part' }).click();
  await page.getByRole('button', { name: 'Open it' }).click();
  await expect(page.getByText(/At step 50/)).toBeVisible();
});

test('a branch leaves the main path alone', async ({ page }) => {
  await page.goto('#/architecture');
  await page.getByRole('radio', { name: 'Graph' }).click();
  await page.getByRole('button', { name: /^Dense dense1/ }).click();
  await page.getByRole('button', { name: 'Start a branch' }).click();
  await page.getByRole('dialog').getByRole('button', { name: /^Dense/ }).first().click();
  const inputs = (id: string) => page.getByRole('row', { name: new RegExp(`^${id} Dense`) }).getByRole('cell').nth(2);
  await expect(inputs('dense2')).toHaveText('dense1');
  await expect(inputs('dense3')).toHaveText('dense1');
});
