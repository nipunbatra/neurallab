/**
 * A scalar automatic-differentiation engine small enough to read in one sitting.
 * An expression is parsed into a graph of elementary operations. `forward` fills in
 * values, `backward` visits the graph in reverse and applies the chain rule, and both
 * return every step they took so the interface can replay them.
 */
export type Op =
  | 'const' | 'var' | 'add' | 'sub' | 'mul' | 'div' | 'neg' | 'pow' | 'exp' | 'log' | 'sin' | 'cos'
  | 'tanh' | 'sigmoid' | 'relu' | 'softplus' | 'abs' | 'max' | 'min';

export interface Node {
  id: number;
  op: Op;
  inputs: number[];
  /** Variable name, a name assigned in the program, or empty. */
  name: string;
  /** Constant value, or the exponent of `pow`. */
  k: number;
  value: number;
  grad: number;
}

export interface Graph {
  nodes: Node[];
  output: number;
  vars: string[];
}

interface OpDef {
  f(v: number[], k: number): number;
  /** Local derivative with respect to each input, given the inputs and the output. */
  d(v: number[], y: number, k: number): number[];
  symbol: string;
  /** LaTeX for the operation applied to argument strings. */
  tex(a: string[], k: number): string;
  /** LaTeX for the local derivatives. */
  dtex(a: string[], y: string, k: number): string[];
}

const paren = (s: string) => (/^[\w.\\{}]+$/.test(s) && !s.startsWith('-') ? s : `(${s})`);
const num = (k: number) => String(+k.toPrecision(4));

export const OPS: Record<Exclude<Op, 'const' | 'var'>, OpDef> = {
  add: { symbol: '+', f: ([a, b]) => a + b, d: () => [1, 1], tex: ([a, b]) => `${a} + ${b}`, dtex: () => ['1', '1'] },
  sub: { symbol: '−', f: ([a, b]) => a - b, d: () => [1, -1], tex: ([a, b]) => `${a} - ${paren(b)}`, dtex: () => ['1', '-1'] },
  mul: { symbol: '×', f: ([a, b]) => a * b, d: ([a, b]) => [b, a], tex: ([a, b]) => `${paren(a)} \\cdot ${paren(b)}`, dtex: ([a, b]) => [b, a] },
  div: { symbol: '÷', f: ([a, b]) => a / b, d: ([a, b]) => [1 / b, -a / (b * b)], tex: ([a, b]) => `\\frac{${a}}{${b}}`, dtex: ([a, b]) => [`\\frac{1}{${b}}`, `-\\frac{${a}}{${b}^2}`] },
  neg: { symbol: '−( )', f: ([a]) => -a, d: () => [-1], tex: ([a]) => `-${paren(a)}`, dtex: () => ['-1'] },
  pow: { symbol: '^', f: ([a], k) => Math.pow(a, k), d: ([a], _, k) => [k * Math.pow(a, k - 1)], tex: ([a], k) => `${paren(a)}^{${num(k)}}`, dtex: ([a], _, k) => [`${num(k)}\\,${paren(a)}^{${num(k - 1)}}`] },
  exp: { symbol: 'exp', f: ([a]) => Math.exp(a), d: (_, y) => [y], tex: ([a]) => `e^{${a}}`, dtex: ([a]) => [`e^{${a}}`] },
  log: { symbol: 'log', f: ([a]) => Math.log(a), d: ([a]) => [1 / a], tex: ([a]) => `\\ln ${paren(a)}`, dtex: ([a]) => [`\\frac{1}{${a}}`] },
  sin: { symbol: 'sin', f: ([a]) => Math.sin(a), d: ([a]) => [Math.cos(a)], tex: ([a]) => `\\sin ${paren(a)}`, dtex: ([a]) => [`\\cos ${paren(a)}`] },
  cos: { symbol: 'cos', f: ([a]) => Math.cos(a), d: ([a]) => [-Math.sin(a)], tex: ([a]) => `\\cos ${paren(a)}`, dtex: ([a]) => [`-\\sin ${paren(a)}`] },
  tanh: { symbol: 'tanh', f: ([a]) => Math.tanh(a), d: (_, y) => [1 - y * y], tex: ([a]) => `\\tanh ${paren(a)}`, dtex: (_, y) => [`1 - ${y}^2`] },
  sigmoid: { symbol: 'σ', f: ([a]) => 1 / (1 + Math.exp(-a)), d: (_, y) => [y * (1 - y)], tex: ([a]) => `\\sigma(${a})`, dtex: (_, y) => [`${y}(1 - ${y})`] },
  relu: { symbol: 'relu', f: ([a]) => (a > 0 ? a : 0), d: ([a]) => [a > 0 ? 1 : 0], tex: ([a]) => `\\max(0, ${a})`, dtex: ([a]) => [`[${a} > 0]`] },
  softplus: { symbol: 'softplus', f: ([a]) => (a > 0 ? a + Math.log1p(Math.exp(-a)) : Math.log1p(Math.exp(a))), d: ([a]) => [1 / (1 + Math.exp(-a))], tex: ([a]) => `\\ln(1 + e^{${a}})`, dtex: ([a]) => [`\\sigma(${a})`] },
  abs: { symbol: '| |', f: ([a]) => Math.abs(a), d: ([a]) => [Math.sign(a)], tex: ([a]) => `|${a}|`, dtex: ([a]) => [`\\mathrm{sign}(${a})`] },
  max: { symbol: 'max', f: ([a, b]) => Math.max(a, b), d: ([a, b]) => (a >= b ? [1, 0] : [0, 1]), tex: ([a, b]) => `\\max(${a}, ${b})`, dtex: ([a, b]) => [`[${a} \\ge ${b}]`, `[${b} > ${a}]`] },
  min: { symbol: 'min', f: ([a, b]) => Math.min(a, b), d: ([a, b]) => (a <= b ? [1, 0] : [0, 1]), tex: ([a, b]) => `\\min(${a}, ${b})`, dtex: ([a, b]) => [`[${a} \\le ${b}]`, `[${b} < ${a}]`] },
};

// ---- parsing ---------------------------------------------------------------

type Ast = { t: 'num'; v: number } | { t: 'id'; name: string } | { t: 'op'; op: Op; args: Ast[]; k?: number };

export class ParseError extends Error {
  at: number;
  constructor(message: string, at: number) { super(message); this.at = at; }
}

const FUNCS: Record<string, Op> = { exp: 'exp', log: 'log', ln: 'log', sin: 'sin', cos: 'cos', tanh: 'tanh', sigmoid: 'sigmoid', relu: 'relu', softplus: 'softplus', abs: 'abs', max: 'max', min: 'min' };

function tokenize(s: string) {
  const out: { v: string; at: number }[] = [];
  const re = /\s*(?:(\d+\.?\d*(?:e[+-]?\d+)?|\.\d+(?:e[+-]?\d+)?)|([A-Za-z_][A-Za-z_0-9]*)|(\*\*|[-+*/^(),=−×·÷]))/giy;
  let i = 0;
  while (i < s.length) {
    if (!s.slice(i).trim()) break;
    re.lastIndex = i;
    const m = re.exec(s);
    if (!m) { const at = i + s.slice(i).search(/\S/); throw new ParseError(`“${s[at]}” is not something an expression can contain.`, at); }
    out.push({ v: ({ '−': '-', '×': '*', '·': '*', '÷': '/', '**': '^' } as Record<string, string>)[m[0].trim()] ?? m[0].trim(), at: i + m[0].length - m[0].trim().length });
    i = re.lastIndex;
  }
  return out;
}

function parseExpr(s: string, offset: number): Ast {
  const tk = tokenize(s);
  let i = 0;
  const peek = () => tk[i]?.v;
  const fail = (m: string) => new ParseError(m, offset + (tk[i]?.at ?? s.length));
  const eat = (v: string) => { if (peek() !== v) throw fail(peek() ? `Expected “${v}” but found “${peek()}”.` : `The expression ends too early. Expected “${v}”.`); i++; };
  const expr = (): Ast => {
    let a = term();
    while (peek() === '+' || peek() === '-') { const op: Op = tk[i++].v === '+' ? 'add' : 'sub'; a = { t: 'op', op, args: [a, term()] }; }
    return a;
  };
  const term = (): Ast => {
    let a = unary();
    while (peek() === '*' || peek() === '/') { const op: Op = tk[i++].v === '*' ? 'mul' : 'div'; a = { t: 'op', op, args: [a, unary()] }; }
    return a;
  };
  const unary = (): Ast => {
    if (peek() === '-') { i++; const a = unary(); return a.t === 'num' ? { t: 'num', v: -a.v } : { t: 'op', op: 'neg', args: [a] }; }
    if (peek() === '+') { i++; return unary(); }
    return power();
  };
  const power = (): Ast => {
    const a = atom();
    if (peek() !== '^') return a;
    i++;
    const b = unary();
    if (a.t === 'num' && b.t === 'num') return { t: 'num', v: Math.pow(a.v, b.v) };
    if (b.t === 'num') return { t: 'op', op: 'pow', args: [a], k: b.v };
    return { t: 'op', op: 'exp', args: [{ t: 'op', op: 'mul', args: [b, { t: 'op', op: 'log', args: [a] }] }] };
  };
  const atom = (): Ast => {
    const t = peek();
    if (t === undefined) throw fail('The expression ends too early.');
    if (t === '(') { i++; const a = expr(); eat(')'); return a; }
    if (/^[\d.]/.test(t)) { i++; return { t: 'num', v: Number(t) }; }
    if (/^[A-Za-z_]/.test(t)) {
      i++;
      if (peek() !== '(') {
        if (t === 'pi') return { t: 'num', v: Math.PI };
        if (FUNCS[t.toLowerCase()] || t === 'sqrt' || t === 'square') throw fail(`${t} needs parentheses, for example ${t}(x).`);
        return { t: 'id', name: t };
      }
      const f = t.toLowerCase();
      if (!FUNCS[f] && f !== 'sqrt' && f !== 'square') { i--; throw fail(`There is no function called ${t}. Try ${Object.keys(FUNCS).slice(0, 8).join(', ')}, or sqrt.`); }
      eat('(');
      const args = [expr()];
      while (peek() === ',') { i++; args.push(expr()); }
      eat(')');
      const need = f === 'max' || f === 'min' ? 2 : 1;
      if (args.length !== need) throw fail(`${t} takes ${need === 1 ? 'one input' : 'two inputs'}.`);
      if (f === 'sqrt') return { t: 'op', op: 'pow', args, k: 0.5 };
      if (f === 'square') return { t: 'op', op: 'pow', args, k: 2 };
      return { t: 'op', op: FUNCS[f], args };
    }
    throw fail(`“${t}” cannot start a value.`);
  };
  if (tk.length === 0) throw new ParseError('Write an expression, for example (w*x + b - y)^2.', offset);
  const a = expr();
  if (i < tk.length) throw fail(`“${peek()}” does not fit here. Write products with *.`);
  return a;
}

/** Rewrites compound operations as the arithmetic they are made of. */
function expand(a: Ast): Ast {
  if (a.t !== 'op') return a;
  const args = a.args.map(expand);
  const n = (v: number): Ast => ({ t: 'num', v });
  const o = (op: Op, ...x: Ast[]): Ast => ({ t: 'op', op, args: x });
  const p = (x: Ast, k: number): Ast => ({ t: 'op', op: 'pow', args: [x], k });
  switch (a.op) {
    case 'sub': return o('add', args[0], o('mul', n(-1), args[1]));
    case 'neg': return o('mul', n(-1), args[0]);
    case 'div': return o('mul', args[0], p(args[1], -1));
    case 'sigmoid': return p(o('add', n(1), o('exp', o('mul', n(-1), args[0]))), -1);
    case 'softplus': return o('log', o('add', n(1), o('exp', args[0])));
    case 'tanh': return shared(o('exp', o('mul', n(2), args[0])), (e) => o('mul', o('add', e, n(-1)), p(o('add', e, n(1)), -1)));
    case 'pow':
      if (a.k === 2 || a.k === 3) return shared(args[0], (x) => (a.k === 2 ? o('mul', x, x) : o('mul', o('mul', x, x), x)));
      return { ...a, args };
    default: return { ...a, args };
  }
}
/** The same object used twice becomes one graph node, so its gradient accumulates. */
const shared = (x: Ast, f: (x: Ast) => Ast): Ast => f(x);

/** `a = tanh(x); L = (a - y)^2` — the last line is the output. */
export function parse(source: string, o: { expand?: boolean } = {}): Graph {
  const nodes: Node[] = [];
  const env = new Map<string, number>();
  const vars: string[] = [];
  const memo = new Map<Ast, number>();
  const push = (op: Op, inputs: number[], name = '', k = 0) => { nodes.push({ id: nodes.length, op, inputs, name, k, value: NaN, grad: 0 }); return nodes.length - 1; };
  const build = (a: Ast): number => {
    const hit = memo.get(a);
    if (hit !== undefined) return hit;
    let id: number;
    if (a.t === 'num') id = push('const', [], '', a.v);
    else if (a.t === 'id') {
      const e = env.get(a.name);
      if (e !== undefined) return e;
      id = push('var', [], a.name);
      env.set(a.name, id);
      vars.push(a.name);
    } else id = push(a.op, a.args.map(build), '', a.k ?? 0);
    memo.set(a, id);
    return id;
  };
  let out = -1;
  let offset = 0;
  for (const line of source.split(/[;\n]/)) {
    if (line.trim()) {
      const m = /^\s*([A-Za-z_]\w*)\s*=(?!=)/.exec(line);
      const body = m ? line.slice(m[0].length) : line;
      let ast = parseExpr(body, offset + (m ? m[0].length : 0));
      if (o.expand) ast = expand(ast);
      out = build(ast);
      if (m) {
        if (vars.includes(m[1])) throw new ParseError(`${m[1]} is used before the line that defines it.`, offset);
        if (nodes[out].op !== 'var') nodes[out].name = m[1];
        env.set(m[1], out);
      }
    }
    offset += line.length + 1;
  }
  if (out < 0) throw new ParseError('Write an expression, for example (w*x + b - y)^2.', 0);
  if (nodes.length > 90) throw new ParseError(`This expression has ${nodes.length} operations. Keep it under 90 so the graph stays readable.`, 0);
  // Keep only what the output depends on, renumbered in evaluation order.
  const need = new Set<number>();
  const visit = (i: number) => { if (!need.has(i)) { need.add(i); nodes[i].inputs.forEach(visit); } };
  visit(out);
  const kept = nodes.filter((n) => need.has(n.id));
  const map = new Map(kept.map((n, i) => [n.id, i]));
  return { nodes: kept.map((n, i) => ({ ...n, id: i, inputs: n.inputs.map((j) => map.get(j)!) })), output: map.get(out)!, vars: vars.filter((v) => kept.some((n) => n.op === 'var' && n.name === v)) };
}

// ---- evaluation ------------------------------------------------------------

export function forward(g: Graph, env: Record<string, number>): number {
  for (const n of g.nodes) {
    if (n.op === 'const') n.value = n.k;
    else if (n.op === 'var') n.value = env[n.name] ?? 0;
    else n.value = OPS[n.op].f(n.inputs.map((i) => g.nodes[i].value), n.k);
  }
  return g.nodes[g.output].value;
}

export interface BackStep {
  node: number;
  /** Gradient of the output with respect to this node, complete when its step runs. */
  grad: number;
  flows: { to: number; local: number; amount: number; before: number; after: number }[];
}

/** Reverse mode. Nodes are stored in evaluation order, so the reverse order is valid. */
export function backward(g: Graph): BackStep[] {
  for (const n of g.nodes) n.grad = 0;
  g.nodes[g.output].grad = 1;
  const steps: BackStep[] = [];
  for (let i = g.output; i >= 0; i--) {
    const n = g.nodes[i];
    if (n.op === 'const' || n.op === 'var') continue;
    const local = OPS[n.op].d(n.inputs.map((j) => g.nodes[j].value), n.value, n.k);
    steps.push({
      node: i, grad: n.grad,
      flows: n.inputs.map((j, a) => {
        const before = g.nodes[j].grad;
        const amount = n.grad * local[a];
        g.nodes[j].grad += amount;
        return { to: j, local: local[a], amount, before, after: g.nodes[j].grad };
      }),
    });
  }
  return steps;
}

export function gradients(g: Graph, env: Record<string, number>): Record<string, number> {
  forward(g, env);
  backward(g);
  return Object.fromEntries(g.nodes.filter((n) => n.op === 'var').map((n) => [n.name, n.grad]));
}

/** Central difference (f(x+h) − f(x−h)) / 2h. */
export function finiteDifference(g: Graph, env: Record<string, number>, name: string, h: number): number {
  const c = { nodes: g.nodes.map((n) => ({ ...n })), output: g.output, vars: g.vars };
  return (forward(c, { ...env, [name]: env[name] + h }) - forward(c, { ...env, [name]: env[name] - h })) / (2 * h);
}

// ---- drawing ---------------------------------------------------------------

/** Column and row for every node: columns by longest path, rows by repeated averaging of neighbours. */
export function layout(g: Graph): { col: number[]; row: number[]; cols: number; rows: number } {
  const n = g.nodes.length;
  const col = new Array<number>(n).fill(0);
  const uses: number[][] = Array.from({ length: n }, () => []);
  for (const v of g.nodes) {
    for (const i of v.inputs) uses[i].push(v.id);
    if (v.inputs.length) col[v.id] = 1 + Math.max(...v.inputs.map((i) => col[i]));
  }
  // Leaves sit just before their first use, which keeps edges short.
  for (const v of g.nodes) if (!v.inputs.length && uses[v.id].length) col[v.id] = Math.min(...uses[v.id].map((u) => col[u])) - 1;
  const cols = Math.max(...col) + 1;
  const layers = Array.from({ length: cols }, (_, c) => g.nodes.filter((v) => col[v.id] === c).map((v) => v.id));
  const rows = Math.max(...layers.map((l) => l.length));
  const row = new Array<number>(n).fill(0);
  layers.forEach((l) => l.forEach((v, i) => { row[v] = i + (rows - l.length) / 2; }));
  for (let it = 0; it < 24; it++) {
    const order = it % 2 ? layers : [...layers].reverse();
    for (const l of order) {
      const want = new Map(l.map((v) => { const near = [...g.nodes[v].inputs, ...uses[v]]; return [v, near.length ? near.reduce((s, q) => s + row[q], 0) / near.length : row[v]] as const; }));
      l.sort((a, b) => want.get(a)! - want.get(b)!);
      // Place as close to the wanted rows as spacing allows, then recentre.
      let last = -Infinity;
      for (const v of l) { row[v] = Math.max(want.get(v)!, last + 1); last = row[v]; }
      const drift = l.reduce((s, v) => s + row[v] - want.get(v)!, 0) / l.length;
      for (const v of l) row[v] -= drift;
    }
  }
  const lo = Math.min(...row);
  for (let i = 0; i < n; i++) row[i] -= lo;
  return { col, row, cols, rows: Math.max(...row) + 1 };
}
