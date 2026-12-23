/** Sequence tasks for the Transformer lab: data, train/validation splits and the reference losses drawn beside the curves. */
import { RNG, hashString } from '../engine/rng';
import { charVocab, encodeChars, encodeWords, makeVocab, type Vocab } from './tokenizer';

export type TaskKind = 'text' | 'copy' | 'reverse' | 'sort' | 'add';

export const TASKS: { value: TaskKind; label: string; about: string }[] = [
  { value: 'text', label: 'Predict text', about: 'Read a text one character at a time and predict the next character everywhere. The last tenth of the text is held out.' },
  { value: 'reverse', label: 'Reverse digits', about: 'After the bar, write the digits in reverse order. One head can solve it by looking at the mirrored position.' },
  { value: 'copy', label: 'Copy digits', about: 'After the bar, repeat the digits. Attention has to look back a fixed distance.' },
  { value: 'sort', label: 'Sort digits', about: 'After the bar, write the digits from small to large. The answer depends on every input digit at once.' },
  { value: 'add', label: 'Modular addition', about: 'Learn a + b modulo a number from part of the addition table, then answer the cells that were held out.' },
];

export interface Batch {
  /** B × T token ids. */
  x: Int32Array;
  /** B × T next tokens; −1 where no loss is taken. */
  y: Int32Array;
  B: number;
  T: number;
}

export interface Task {
  kind: TaskKind;
  vocab: Vocab;
  /** Longest sequence the model reads. */
  context: number;
  train(B: number, rng: RNG): Batch;
  /** Fixed held-out batches; the same every time. */
  validation: Batch[];
  /** Mean loss of guessing uniformly over the vocabulary. */
  uniform: number;
  /** Held-out loss of a smoothed table of which token follows which, counted on the training part. */
  bigram: number;
  trainSize: number;
  valSize: number;
  unit: string;
  prompt: number[];
  encode(text: string): { ids: number[]; skipped: string[] };
  decode(ids: ArrayLike<number>): string;
  /** Where the answer starts, for tasks with one. */
  answerAt: number | null;
}

/** Conditional cross-entropy of an add-α bigram table fitted on `train` pairs and scored on `val` pairs. */
export function bigramLoss(V: number, train: Iterable<[number, number]>, val: Iterable<[number, number]>, alpha = 0.1): number {
  const c = new Float64Array(V * V).fill(alpha);
  const row = new Float64Array(V).fill(alpha * V);
  for (const [a, b] of train) { c[a * V + b]++; row[a]++; }
  let s = 0;
  let n = 0;
  for (const [a, b] of val) { s -= Math.log(c[a * V + b] / row[a]); n++; }
  return n ? s / n : NaN;
}

function* pairs(b: Batch): Generator<[number, number]> {
  for (let i = 0; i < b.y.length; i++) if (b.y[i] >= 0) yield [b.x[i], b.y[i]];
}

export interface TaskConfig {
  task: TaskKind;
  text: string;
  context: number;
  /** Digits per sequence for copy, reverse and sort. */
  length: number;
  /** Modulus of the addition task. */
  modulus: number;
  /** Share of the addition table used for training. */
  tableShare: number;
  seed: number;
}

export function makeTask(c: TaskConfig): Task {
  return c.task === 'text' ? textTask(c) : c.task === 'add' ? additionTask(c) : digitTask(c);
}

function textTask(c: TaskConfig): Task {
  const vocab = charVocab(c.text);
  const { ids } = encodeChars(vocab, c.text);
  const V = vocab.tokens.length;
  if (ids.length < 200) throw new Error(`This text has ${ids.length} characters. Paste at least 200 so there is something to learn and something to hold out.`);
  if (V < 2) throw new Error('This text repeats a single character, so there is nothing to predict.');
  const cut = Math.floor(ids.length * 0.9);
  const T = Math.min(c.context, ids.length - cut - 2, cut - 2);
  const window = (starts: number[]): Batch => {
    const B = starts.length;
    const x = new Int32Array(B * T);
    const y = new Int32Array(B * T);
    starts.forEach((s, b) => { for (let t = 0; t < T; t++) { x[b * T + t] = ids[s + t]; y[b * T + t] = ids[s + t + 1]; } });
    return { x, y, B, T };
  };
  // Windows tile the held-out tail; at most 32 of them, evenly spread.
  const last = ids.length - T - 1;
  const n = Math.min(32, Math.max(1, Math.floor((last - cut) / T) + 1));
  const starts = [...new Set(Array.from({ length: n }, (_, i) => (n === 1 ? cut : Math.round(cut + (i * (last - cut)) / (n - 1)))))];
  const validation: Batch[] = [];
  for (let i = 0; i < starts.length; i += 16) validation.push(window(starts.slice(i, i + 16)));
  const all = function* (a: number, b: number): Generator<[number, number]> { for (let i = a; i < b - 1; i++) yield [ids[i], ids[i + 1]]; };
  return {
    kind: 'text', vocab, context: T, validation, uniform: Math.log(V),
    bigram: bigramLoss(V, all(0, cut), (function* () { for (const b of validation) yield* pairs(b); })()),
    trainSize: cut, valSize: ids.length - cut, unit: 'characters',
    train: (B, rng) => window(Array.from({ length: B }, () => rng.int(cut - T))),
    prompt: ids.slice(0, Math.min(T, 28)), answerAt: null,
    encode: (t) => encodeChars(vocab, t), decode: (q) => Array.from(q, (i) => vocab.tokens[i]).join(''),
  };
}

const DIGITS = [...'0123456789', '|'];
const BAR = 10;

function digitTask(c: TaskConfig): Task {
  const n = c.length;
  const vocab = makeVocab(DIGITS);
  const T = 2 * n;
  const solve = (d: number[]) => (c.task === 'copy' ? d : c.task === 'reverse' ? [...d].reverse() : [...d].sort((a, b) => a - b));
  // The split is a property of the digits themselves, so no problem can be in both parts.
  const held = (d: number[]) => hashString(`${c.seed}:${d.join('')}`) % 5 === 0;
  const make = (B: number, rng: RNG, wantHeld: boolean): Batch => {
    const x = new Int32Array(B * T);
    const y = new Int32Array(B * T).fill(-1);
    for (let b = 0; b < B; b++) {
      let d: number[];
      do d = Array.from({ length: n }, () => rng.int(10)); while (held(d) !== wantHeld);
      const s = [...d, BAR, ...solve(d)];
      for (let t = 0; t < T; t++) {
        x[b * T + t] = s[t];
        if (t >= n) y[b * T + t] = s[t + 1];
      }
    }
    return { x, y, B, T };
  };
  const vr = new RNG(`validation ${c.seed}`);
  const validation = Array.from({ length: 8 }, () => make(25, vr, true));
  const sample = make(2000, new RNG(`bigram ${c.seed}`), false);
  const first = validation[0].x.slice(0, T);
  return {
    kind: c.task, vocab, context: T, validation, uniform: Math.log(vocab.tokens.length),
    bigram: bigramLoss(vocab.tokens.length, pairs(sample), (function* () { for (const b of validation) yield* pairs(b); })()),
    trainSize: Math.round(0.8 * 10 ** n), valSize: Math.round(0.2 * 10 ** n), unit: 'possible sequences',
    train: (B, rng) => make(B, rng, false), prompt: Array.from(first), answerAt: n,
    encode: (t) => encodeChars(vocab, t.replace(/\s+/g, '')), decode: (q) => Array.from(q, (i) => vocab.tokens[i]).join(''),
  };
}

function additionTask(c: TaskConfig): Task {
  const p = c.modulus;
  const vocab = makeVocab([...Array.from({ length: p }, (_, i) => String(i)), '+', '=']);
  const T = 4;
  const order = new RNG(`table ${c.seed}`).permutation(p * p);
  const cut = Math.max(1, Math.min(p * p - 1, Math.round(p * p * c.tableShare)));
  const make = (cells: ArrayLike<number>): Batch => {
    const B = cells.length;
    const x = new Int32Array(B * T);
    const y = new Int32Array(B * T).fill(-1);
    for (let b = 0; b < B; b++) {
      const i = Math.floor(cells[b] / p);
      const j = cells[b] % p;
      x.set([i, p, j, p + 1], b * T);
      y[b * T + 3] = (i + j) % p;
    }
    return { x, y, B, T };
  };
  const trainCells = order.slice(0, cut);
  const valCells = order.slice(cut);
  const validation: Batch[] = [];
  for (let i = 0; i < valCells.length; i += 64) validation.push(make(valCells.slice(i, i + 64)));
  return {
    kind: 'add', vocab, context: T, validation, uniform: Math.log(vocab.tokens.length),
    bigram: bigramLoss(vocab.tokens.length, pairs(make(trainCells)), (function* () { for (const b of validation) yield* pairs(b); })()),
    trainSize: cut, valSize: p * p - cut, unit: 'sums', answerAt: 3,
    train: (B, rng) => make(Int32Array.from({ length: Math.min(B, cut) }, () => trainCells[rng.int(cut)])),
    prompt: Array.from(validation[0].x.slice(0, T)),
    encode: (t) => encodeWords(vocab, t.replace(/([+=])/g, ' $1 ')), decode: (q) => Array.from(q, (i) => vocab.tokens[i]).join(' '),
  };
}
