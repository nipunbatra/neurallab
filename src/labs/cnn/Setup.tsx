import { fieldSize, plan, type Block, type CnnNet } from '../../cnn/net';
import type { CnnConfig, CnnStatic } from '../../cnn/config';
import { ACTIVATIONS, analyzeGraph } from '../../nn/layers';
import { OPTIMIZERS } from '../../nn/optim';
import { BACKENDS } from '../../nn/tf/types';
import { Button, Check, Group, Level, Note, Panel, Segmented, Select, Slider } from '../../ui/controls';
import { compact, int } from '../../ui/format';

const nums = (v: number[], unit = '') => v.map((n) => ({ value: n, label: `${n}${unit}` }));

export function Setup({ cfg, set, info }: { cfg: CnnConfig; set(p: Partial<CnnConfig>): void; info: CnnStatic | undefined }) {
  const net = (p: Partial<CnnNet>) => set({ net: { ...cfg.net, ...p } });
  const block = (i: number, p: Partial<Block>) => net({ blocks: cfg.net.blocks.map((b, j) => (j === i ? { ...b, ...p } : b)) });
  const { info: a, denseInfo, width } = plan(cfg.net, cfg.size, cfg.denseWidth);
  const rejected = cfg.engine !== 'auto' && info && info.engine.name !== cfg.engine ? info.tried.find((t) => t.name === cfg.engine) : undefined;
  return (
    <>
      <Group title="Images">
        <Segmented label="Image size" showLabel fill value={cfg.size} onChange={(size) => set({ size })} options={[{ value: 28, label: '28 by 28' }, { value: 14, label: '14 by 14' }]} />
        <Slider label="Training images" value={cfg.train} min={100} max={5000} step={100} int onChange={(train) => set({ train })} hint="1,000 other images are held out for validation." />
        <Level from="advanced"><Slider label="Selection seed" value={cfg.dataSeed} min={0} max={99} int onChange={(dataSeed) => set({ dataSeed })} hint="Decides which images train and which validate." /></Level>
      </Group>
      <Group title="Convolutional network">
        {cfg.net.blocks.map((b, i) => (
          <fieldset key={i} className="cnn-block">
            <legend>Block {i + 1}</legend>
            {cfg.net.blocks.length > 1 && <Button size="sm" variant="quiet" icon="trash" aria-label={`Remove block ${i + 1}`} onClick={() => net({ blocks: cfg.net.blocks.filter((_, j) => j !== i) })} />}
            <Select label="Filters" value={b.filters} onChange={(filters) => block(i, { filters })} options={nums([2, 4, 8, 12, 16, 24, 32])} />
            <Select label="Kernel" value={b.kernel} onChange={(kernel) => block(i, { kernel })} options={[1, 3, 5, 7].map((k) => ({ value: k, label: `${k} by ${k}` }))} />
            <Select label="Stride" value={b.stride} onChange={(stride) => block(i, { stride })} options={nums([1, 2, 3])} />
            <Select label="Padding" value={b.padding} onChange={(padding) => block(i, { padding })} options={[{ value: 'same', label: 'Same' }, { value: 'valid', label: 'None' }]} />
            <Select label="Pooling, 2 by 2" value={b.pool} onChange={(pool) => block(i, { pool })} options={[{ value: 'max', label: 'Maximum' }, { value: 'avg', label: 'Average' }, { value: 'none', label: 'None' }]} />
          </fieldset>
        ))}
        {cfg.net.blocks.length < 3 && <Button size="sm" onClick={() => net({ blocks: [...cfg.net.blocks, { filters: 16, kernel: 3, stride: 1, padding: 'same', pool: 'none' }] })}>Add a block</Button>}
        <Select label="Activation" value={cfg.net.activation} onChange={(activation) => net({ activation })} options={ACTIVATIONS} />
        <Check label="Batch normalization" checked={cfg.net.norm} onChange={(norm) => net({ norm })} />
        <Select label="From maps to digits" value={cfg.net.head} onChange={(head) => net({ head })} options={[{ value: 'flatten', label: 'Use every position' }, { value: 'gap', label: 'Average each map' }]} />
        <Select label="Extra dense layer" value={cfg.net.dense} onChange={(dense) => net({ dense })} options={[{ value: 0, label: 'None' }, ...nums([16, 32, 64, 128], ' units')]} />
      </Group>
      <Group title="Dense network">
        <Select
          label="Hidden units" value={cfg.denseWidth} onChange={(denseWidth) => set({ denseWidth })}
          options={[{ value: 0, label: 'Match the parameter count' }, ...nums([32, 64, 128, 256], ' units')]}
          hint={a.ok ? `${int(width)} units, ${compact(denseInfo.totalParams)} parameters against ${compact(a.totalParams)}.` : undefined}
        />
      </Group>
      <Group title="Training">
        <Slider label="Epochs" value={cfg.epochs} min={1} max={40} int onChange={(epochs) => set({ epochs })} />
        <Slider label="Learning rate" value={cfg.lr} min={0.0001} max={0.5} log onChange={(lr) => set({ lr })} />
        <Level from="advanced">
          <Select label="Optimizer" value={cfg.optimizer} onChange={(optimizer) => set({ optimizer })} options={OPTIMIZERS} />
          <Select label="Batch size" value={cfg.batchSize} onChange={(batchSize) => set({ batchSize })} options={nums([8, 16, 32, 64, 128])} />
          <Slider label="Weight seed" value={cfg.seed} min={0} max={99} int onChange={(seed) => set({ seed })} />
        </Level>
      </Group>
      <Group title="Engine">
        <Select label="Compute with" value={cfg.engine} onChange={(engine) => set({ engine })} options={[{ value: 'auto', label: 'The best available' }, ...BACKENDS]} />
        {rejected && <Note kind="warn">{rejected.label} is not in use. {rejected.reason} {info!.engine.label} is computing instead.</Note>}
        {info && <p className="small muted">{info.engine.label} passed a check against the 64-bit reference engine on this device. Its largest error was {(100 * Math.max(info.engine.forwardError, info.engine.gradientError, info.engine.updateError)).toFixed(5)}% of the largest value compared.</p>}
      </Group>
    </>
  );
}

const NAMES: Record<string, string> = { conv2d: 'Convolution', maxpool: 'Maximum pooling', avgpool: 'Average pooling', batchnorm: 'Batch normalization', activation: 'Activation', flatten: 'Flatten', globalavgpool: 'Average of each map', dense: 'Dense', input: 'Image' };
export const layerName = (type: string, id: string): string => {
  const n = /\d+$/.exec(id)?.[0];
  return id === 'out' ? 'Output' : `${NAMES[type] ?? type}${n && type !== 'dense' ? ` ${n}` : ''}`;
};
export const shapeText = (s: number[]): string => (s.length === 1 ? int(s[0]) : s.join(' × '));

export function LayerTable({ cfg }: { cfg: CnnConfig }) {
  const p = plan(cfg.net, cfg.size, cfg.denseWidth);
  if (!p.info.ok) return null;
  const rows = (g: typeof p.cnn, a: ReturnType<typeof analyzeGraph>, field: boolean) => a.order.map((n) => {
    const { id } = n;
    const i = a.nodes[id];
    const f = field && n.type !== 'input' && n.type !== 'flatten' ? Math.min(cfg.size, fieldSize(g, id)) : null;
    return (
      <tr key={id}>
        <td>{layerName(n.type, id)}</td><td className="n">{shapeText(i.shape!)}</td><td className="n">{i.paramCount ? int(i.paramCount) : '–'}</td><td className="n">{i.macs ? int(i.macs) : '–'}</td>
        {field && <td className="n">{f ? `${f} × ${f}` : '–'}</td>}
      </tr>
    );
  });
  return (
    <Panel w={12} title="Layers and cost" note="A convolution reuses each kernel at every position, so it needs few parameters but many multiplications. Matching parameter counts therefore does not match the amount of arithmetic.">
      <div className="scroll-x">
        <table className="data">
          <thead><tr><th>Convolutional network</th><th className="n">Output shape</th><th className="n">Parameters</th><th className="n">Multiplications per image</th><th className="n">Pixels each value sees</th></tr></thead>
          <tbody>{rows(p.cnn, p.info, true)}<tr><td><b>Total</b></td><td /><td className="n"><b>{int(p.info.totalParams)}</b></td><td className="n"><b>{int(p.info.totalMacs)}</b></td><td /></tr></tbody>
          <thead><tr><th style={{ paddingTop: '1rem' }}>Dense network</th><th /><th /><th /><th /></tr></thead>
          <tbody>{rows(p.dense, p.denseInfo, false)}<tr><td><b>Total</b></td><td /><td className="n"><b>{int(p.denseInfo.totalParams)}</b></td><td className="n"><b>{int(p.denseInfo.totalMacs)}</b></td><td /></tr></tbody>
        </table>
      </div>
    </Panel>
  );
}
