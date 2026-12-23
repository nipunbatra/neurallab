import type { Dataset, FeatureId } from '../data/tabular';
import type { GraphSpec, NodeSpec } from '../nn/layers';
import type { LabConfig } from '../nn/session';
import type { LossKind } from '../nn/trainer';

export interface ExportJob {
  title: string;
  cfg: LabConfig;
  graph: GraphSpec;
  loss: LossKind;
  dataset: Dataset;
}

export const isSequenceOrImage = (g: GraphSpec) => (g.nodes.find((n) => n.type === 'input')!.shape?.length ?? 1) > 1;

/** Shortest decimal that reads back as the same double. */
export const lit = (v: number) => (Object.is(v, -0) ? '0' : String(v));

export function wrap(items: string[], indent = '    ', width = 100): string {
  const lines: string[] = [];
  let cur = indent;
  for (const it of items) {
    if (cur.length + it.length + 2 > width) {
      lines.push(cur.trimEnd());
      cur = indent;
    }
    cur += `${it}, `;
  }
  lines.push(cur.trimEnd());
  return lines.join('\n');
}

export const pyId = (id: string) => id.replace(/\W/g, '_').replace(/^(\d)/, '_$1');

export const FEATURE_PY: Record<FeatureId, (xp: string) => string> = {
  x1: () => 'x1', x2: () => 'x2', x1sq: () => 'x1**2', x2sq: () => 'x2**2', x1x2: () => 'x1 * x2',
  sinx1: (n) => `${n}.sin(2 * x1)`, sinx2: (n) => `${n}.sin(2 * x2)`, radius: (n) => `${n}.hypot(x1, x2)`,
};

/** The same data section for both Python exports: raw values, the split, feature maps, and scaling fitted on training rows. */
export function pythonData(job: ExportJob): string {
  const { dataset: ds, cfg } = job;
  const order: FeatureId[] = ['x1', 'x2', 'x1sq', 'x2sq', 'x1x2', 'sinx1', 'sinx2', 'radius'];
  const usable = order.filter((f) => cfg.features.includes(f) && (ds.d > 1 || ['x1', 'x1sq', 'sinx1'].includes(f)));
  const maps = (usable.length ? usable : order.slice(0, Math.min(2, ds.d))).map((f) => FEATURE_PY[f]('np'));
  const extra = Array.from({ length: Math.max(0, ds.d - 2) }, (_, j) => `X[:, ${j + 2}]`);
  return `# The exact data used in the browser: inputs, targets, and split (0 train, 1 validation, 2 test).
X = np.array([
${wrap(Array.from(ds.X, lit))}
]).reshape(-1, ${ds.d})
y = np.array([
${wrap(Array.from(ds.y, lit))}
])
split = np.array([
${wrap(Array.from(ds.split, String))}
])


def features(X):
    x1${ds.d > 1 ? ', x2' : ''} = X[:, 0]${ds.d > 1 ? ', X[:, 1]' : ''}
    return np.stack([${[...maps, ...extra].join(', ')}], axis=1)


F_all = features(X)
F_train = F_all[split == 0]
${cfg.scaler === 'standard' ? 'shift, scale = F_train.mean(0), F_train.std(0)  # fitted on training rows only\nscale[scale < 1e-6] = 1.0'
    : cfg.scaler === 'minmax' ? 'lo, hi = F_train.min(0), F_train.max(0)  # fitted on training rows only\nshift, scale = (lo + hi) / 2, np.where(hi > lo, (hi - lo) / 2, 1.0)' : 'shift, scale = 0.0, 1.0'}
Z = (F_all - shift) / scale`;
}

export function pythonSchedule(kind: string): string {
  const body: Record<string, string> = {
    constant: 'return 1.0',
    step: 'return 0.5 ** min(4, math.floor(u * 5))',
    exponential: 'return 0.01 ** u',
    cosine: 'return 0.5 * (1 + math.cos(math.pi * u))',
    warmupCosine: 'return max(u / 0.1, 0.01) if u < 0.1 else 0.5 * (1 + math.cos(math.pi * (u - 0.1) / 0.9))',
    inverse: 'return 1 / (1 + 9 * u)',
  };
  return `def lr_factor(t, total):
    """Multiplier on the learning rate at epoch t (fractional) of total."""
    u = min(1.0, t / max(total, 1e-9))
    ${body[kind]}`;
}

export const usesSamePadding = (n: NodeSpec) => n.type === 'conv2d' && n.padding === 'same';
