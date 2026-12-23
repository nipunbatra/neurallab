import { describe, expect, it } from 'vitest';
import { ParseError, backward, finiteDifference, forward, gradients, layout, parse } from '../src/autodiff/scalar';
import { Tensor } from '../src/engine/tensor';

const CASES: [string, Record<string, number>][] = [
  ['(w*x + b - y)^2', { w: 0.7, x: 1.3, b: -0.2, y: 0.4 }],
  ['z = w*x + b; p = sigmoid(z); L = -(y*log(p) + (1 - y)*log(1 - p))', { w: 0.7, x: 1.3, b: -0.2, y: 1 }],
  ['x*y + sin(x)/y', { x: 0.9, y: -1.4 }],
  ['a = tanh(u*x + v); b = tanh(v*x - u); (a*b + a)^3', { u: 0.3, x: 0.8, v: -0.5 }],
  ['relu(x - 1) + softplus(-x) + abs(y) + max(x, y) - min(x*y, 2)', { x: 1.7, y: 0.6 }],
  ['exp(-x^2/2) * sqrt(y) + cos(x)^2', { x: 0.4, y: 2.2 }],
  ['x^y', { x: 1.8, y: 2.3 }],
];

describe('scalar autodiff', () => {
  for (const [src, env] of CASES)
    for (const expand of [false, true])
      it(`${src}${expand ? ' (expanded)' : ''} matches finite differences`, () => {
        const g = parse(src, { expand });
        const d = gradients(g, env);
        for (const v of g.vars) expect(d[v]).toBeCloseTo(finiteDifference(g, env, v, 1e-5), 6);
      });
  it('expansion changes the graph, not the value or the gradient', () => {
    for (const [src, env] of CASES) {
      const a = parse(src);
      const b = parse(src, { expand: true });
      expect(b.nodes.length).toBeGreaterThanOrEqual(a.nodes.length);
      expect(forward(b, env)).toBeCloseTo(forward(a, env), 12);
      const [ga, gb] = [gradients(a, env), gradients(b, env)];
      for (const v of a.vars) expect(gb[v]).toBeCloseTo(ga[v], 10);
    }
  });
  it('agrees with the tensor engine used for training', () => {
    const env = { w: 0.7, x: 1.3, b: -0.2, y: 0.4 };
    const t = Object.fromEntries(Object.entries(env).map(([k, v]) => [k, new Tensor([v], [1], true)]));
    t.w.mul(t.x).add(t.b).tanh().sub(t.y).square().sum().backward();
    const g = gradients(parse('(tanh(w*x + b) - y)^2'), env);
    for (const k of Object.keys(env)) expect(g[k]).toBeCloseTo(t[k].grad![0], 14);
  });
  it('accumulates when a variable is used twice', () => {
    const g = parse('x*x + x');
    forward(g, { x: 3 });
    const s = backward(g);
    expect(g.nodes.find((n) => n.name === 'x')!.grad).toBe(7);
    expect(s.flatMap((q) => q.flows).filter((f) => g.nodes[f.to].name === 'x').length).toBe(3);
  });
  it('explains mistakes and where they are', () => {
    for (const [s, m] of [['x +', /ends too early/], ['x $ y', /not something/], ['foo(x)', /no function called foo/], ['2 x', /products with \*/], ['tanh', /parentheses/], ['max(x)', /two inputs/], ['', /Write an expression/]] as const)
      expect(() => parse(s)).toThrow(m);
    try { parse('x * $'); } catch (e) { expect((e as ParseError).at).toBe(4); }
  });
  it('precedence: unary minus, powers and division', () => {
    const v = (s: string) => forward(parse(s), { x: 3 });
    expect(v('-x^2')).toBe(-9);
    expect(v('2^3^2')).toBe(512);
    expect(v('12/x/2')).toBe(2);
    expect(v('1 - 2 - x')).toBe(-4);
  });
  it('lays nodes out without overlaps and with inputs to the left', () => {
    const g = parse(CASES[3][0], { expand: true });
    const l = layout(g);
    for (const n of g.nodes) for (const i of n.inputs) expect(l.col[i]).toBeLessThan(l.col[n.id]);
    for (const a of g.nodes) for (const b of g.nodes) if (a.id < b.id && l.col[a.id] === l.col[b.id]) expect(Math.abs(l.row[a.id] - l.row[b.id])).toBeGreaterThan(0.999);
  });
});
