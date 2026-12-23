import { expect, test, type Page } from '@playwright/test';

const LABS = ['playground', 'lessons', 'autodiff', 'optimization', 'architecture', 'classical', 'generalization', 'evaluation', 'cnn', 'transformer', 'sequences', 'probability', 'generative', 'representation', 'experiments', 'weights', 'verification'];

/** Collects everything a page complains about. */
function watch(page: Page): string[] {
  const out: string[] = [];
  page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warning') out.push(`${m.type()}: ${m.text()}`); });
  page.on('pageerror', (e) => out.push(`exception: ${e.message}`));
  page.on('response', (r) => { if (r.status() >= 400) out.push(`${r.status()}: ${r.url()}`); });
  return out;
}

for (const lab of LABS)
  test(`${lab} opens cleanly in both themes and all modes`, async ({ page }) => {
    const problems = watch(page);
    const outside: string[] = [];
    page.on('request', (r) => { if (!/^(http:\/\/localhost|data:|blob:)/.test(r.url())) outside.push(r.url()); });
    for (const [theme, mode] of [['light', 'beginner'], ['dark', 'research'], ['dark', 'presentation'], ['light', 'advanced']]) {
      await page.addInitScript(([t, m]) => localStorage.setItem('neurallab-prefs', JSON.stringify({ state: { theme: t, mode: m }, version: 0 })), [theme, mode]);
      await page.goto(`#/${lab}`);
      await page.reload();
      await expect(page.locator('.page h1')).toBeAttached();
      await page.waitForTimeout(500);
      const over = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      expect(over, `${theme} ${mode}: wider than the window`).toBeLessThanOrEqual(0);
      const unnamed = await page.evaluate(() => [...document.querySelectorAll('button, input, select, [role=button], a[href]')].filter((e) => {
        const l = (e as HTMLInputElement).labels;
        return !(e.getAttribute('aria-label') || e.getAttribute('aria-labelledby') || e.textContent?.trim() || (l && l.length && l[0].textContent?.trim()) || e.getAttribute('title')) && (e as HTMLElement).offsetParent;
      }).map((e) => e.outerHTML.slice(0, 160)));
      expect(unnamed, 'controls without a name').toEqual([]);
    }
    expect(problems).toEqual([]);
    expect(outside, 'requests to other servers').toEqual([]);
  });

test('the navigation reaches every lab', async ({ page, isMobile }) => {
  await page.goto('');
  for (const name of ['Backpropagation', 'Classical methods', 'Weight space']) {
    if (isMobile) await page.getByRole('button', { name: 'Open the list of labs' }).click();
    await page.getByRole('link', { name, exact: true }).click();
    await expect(page.getByRole('heading', { level: 1, name })).toBeVisible();
  }
});
