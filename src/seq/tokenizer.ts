/** Tokens are single characters or, for the arithmetic task, whole numbers. */
export interface Vocab {
  tokens: string[];
  index: Map<string, number>;
}

export const makeVocab = (tokens: string[]): Vocab => ({ tokens, index: new Map(tokens.map((t, i) => [t, i])) });

/** Every distinct character of the text, sorted, so the same text always gives the same ids. */
export const charVocab = (text: string): Vocab => makeVocab([...new Set(text)].sort());

export function encodeChars(v: Vocab, text: string): { ids: number[]; skipped: string[] } {
  const ids: number[] = [];
  const skipped: string[] = [];
  for (const ch of text) {
    const i = v.index.get(ch);
    if (i === undefined) skipped.push(ch);
    else ids.push(i);
  }
  return { ids, skipped };
}

/** Whitespace-separated tokens, for tasks whose tokens can be longer than one character. */
export function encodeWords(v: Vocab, text: string): { ids: number[]; skipped: string[] } {
  const ids: number[] = [];
  const skipped: string[] = [];
  for (const w of text.trim().split(/\s+/).filter(Boolean)) {
    const i = v.index.get(w);
    if (i === undefined) skipped.push(w);
    else ids.push(i);
  }
  return { ids, skipped };
}

export const showToken = (t: string): string => (t === ' ' ? '␣' : t === '\n' ? '⏎' : t === '\t' ? '⇥' : t);
