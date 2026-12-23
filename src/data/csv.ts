/** RFC 4180-style CSV parsing and conversion of a table into a dataset configuration. */
import type { DataConfig, Task } from './tabular';

export interface Table {
  header: string[];
  rows: string[][];
}

export function parseCsv(text: string): Table {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = '';
  let quoted = false;
  const sep = guessSeparator(text);
  const endCell = () => {
    row.push(cell.trim());
    cell = '';
  };
  const endRow = () => {
    endCell();
    if (row.some((c) => c !== '')) rows.push(row);
    row = [];
  };
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quoted) {
      if (c === '"' && text[i + 1] === '"') {
        cell += '"';
        i++;
      } else if (c === '"') quoted = false;
      else cell += c;
    } else if (c === '"') quoted = true;
    else if (c === sep) endCell();
    else if (c === '\n') endRow();
    else if (c !== '\r') cell += c;
  }
  if (cell !== '' || row.length) endRow();
  if (rows.length === 0) throw new Error('The file has no rows.');
  const numeric = (r: string[]) => r.filter((c) => c !== '' && Number.isFinite(Number(c))).length;
  const hasHeader = numeric(rows[0]) === 0 || (rows.length > 1 && numeric(rows[0]) < numeric(rows[1]));
  const width = rows[0].length;
  const header = hasHeader ? rows.shift()! : Array.from({ length: width }, (_, i) => `column ${i + 1}`);
  return { header, rows: rows.filter((r) => r.length === width) };
}

function guessSeparator(text: string): string {
  const line = text.slice(0, text.indexOf('\n') < 0 ? undefined : text.indexOf('\n'));
  return [',', ';', '\t'].reduce((best, s) => (line.split(s).length > line.split(best).length ? s : best), ',');
}

export const isNumericColumn = (t: Table, j: number) =>
  t.rows.length > 0 && t.rows.every((r) => r[j] !== '' && Number.isFinite(Number(r[j])));

/** Few distinct values, or any text, reads as a class label. */
export function guessTask(t: Table, target: number): Task {
  if (!isNumericColumn(t, target)) return 'classification';
  const distinct = new Set(t.rows.map((r) => r[target]));
  return distinct.size <= Math.min(10, Math.max(2, t.rows.length / 10)) ? 'classification' : 'regression';
}

export function tableToConfig(t: Table, features: number[], target: number, task: Task, base: DataConfig): DataConfig {
  if (features.length === 0) throw new Error('Choose at least one numeric input column.');
  const bad = features.find((j) => !isNumericColumn(t, j));
  if (bad !== undefined) throw new Error(`"${t.header[bad]}" has empty or non-numeric cells, so it cannot be an input.`);
  let classNames: string[] | undefined;
  let y: number[];
  if (task === 'classification') {
    classNames = [...new Set(t.rows.map((r) => r[target]))].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    if (classNames.length < 2) throw new Error(`"${t.header[target]}" has only one distinct value, so there is nothing to classify.`);
    if (classNames.length > 12) throw new Error(`"${t.header[target]}" has ${classNames.length} distinct values. Classification supports up to 12.`);
    y = t.rows.map((r) => classNames!.indexOf(r[target]));
  } else {
    if (!isNumericColumn(t, target)) throw new Error(`"${t.header[target]}" is not numeric, so it cannot be a regression target.`);
    y = t.rows.map((r) => Number(r[target]));
  }
  return {
    ...base, kind: 'csv', csvTask: task, classNames, names: features.map((j) => t.header[j]), targetName: t.header[target],
    points: t.rows.map((r, i) => ({ x: features.map((j) => Number(r[j])), y: y[i] })),
    n: t.rows.length, dims: features.length,
  };
}

export function toCsv(header: string[], rows: (string | number)[][]): string {
  const esc = (v: string | number) => {
    const s = String(v);
    return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
  };
  return [header, ...rows].map((r) => r.map(esc).join(',')).join('\n') + '\n';
}
