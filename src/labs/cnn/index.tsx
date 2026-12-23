import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { plan } from '../../cnn/net';
import { defaultCnnConfig, type CnnConfig, type CnnSnap } from '../../cnn/config';
import { useLoop } from '../../lib/loop';
import { describeBackend } from '../../nn/tf/types';
import { LineChart } from '../../ui/charts';
import { Lab, Note, Panel, RunBar, Tabs, toast } from '../../ui/controls';
import { compact, duration, fmt, int, pct } from '../../ui/format';
import { useColors } from '../../ui/theme';
import { DigitPanel, toInput, type Source } from './Digit';
import { Inside, fit, type Sel } from './Inside';
import { TrainedKernels, Workbench } from './Kernels';
import { LayerTable, Setup } from './Setup';
import { Mistakes, ShiftTest, TestSet, se } from './Tests';
import './cnn.css';

const create = () => new Worker(new URL('../../workers/cnn.worker.ts', import.meta.url), { type: 'module' });
const merge = (prev: CnnSnap | null, next: CnnSnap): CnnSnap => ({ ...next, static: next.static ?? prev?.static });

export default function ConvolutionalNetworks() {
  const [cfg, setCfg] = useState<CnnConfig>(() => ({ ...defaultCnnConfig, base: document.baseURI }));
  const problems = useMemo(() => plan(cfg.net, cfg.size, cfg.denseWidth).info.errors, [cfg]);
  // A network that cannot be built stays on screen as a message; the last working one keeps running.
  const good = useRef(cfg);
  if (problems.length === 0) good.current = cfg;
  const loop = useLoop<CnnSnap, CnnConfig>(create, good.current, { merge });
  const { snap } = loop;
  const info = snap?.static;
  const [source, setSource] = useState<Source>({ kind: 'val', i: 0 });
  const [want, setWant] = useState<Sel>({ layer: 'conv1', ch: 0, input: 0, r: 13, c: 13 });
  const sel = useMemo(() => (info ? fit(want, info) : want), [want, info]);

  // Only the newest drawing matters, so while one is being processed the next one waits and replaces any before it.
  const flight = useRef<{ busy: boolean; next: Source | null }>({ busy: false, next: null });
  const send = useCallback((s: Source) => {
    if (!info) return;
    const f = flight.current;
    if (f.busy) { f.next = s; return; }
    f.busy = true;
    const { px, label } = toInput(s, info);
    loop.call('image', [px, label], true).catch((e: Error) => toast(e.message)).finally(() => {
      f.busy = false;
      const n = f.next;
      f.next = null;
      if (n) send(n);
    });
  }, [info]);
  useEffect(() => send(source), [source, send]);

  const say = (e: Error) => toast(e.message);
  return (
    <Lab
      title="Convolutional networks" lead="Train a small convolutional network to read handwritten digits, and compare it with a dense network trained on the same images. Then open it up and see what each part computes."
      controls={<Setup cfg={cfg} set={(p) => setCfg((q) => ({ ...q, ...p }))} info={info} />}
    >
      <RunBar
        running={loop.running} onToggle={loop.toggle} onStep={() => void loop.call('batch', [], true).catch(say)} onReset={loop.reset} busy={loop.busy} stepLabel="Train on one batch"
        engine={info ? describeBackend(info.engine) : undefined}
        stats={snap ? [
          { label: 'Epoch', value: int(snap.epoch), sub: snap.progress > 0 ? `and ${pct(snap.progress, 0)}` : undefined },
          { label: 'Convolutional accuracy', value: pct(snap.now.cnn.accuracy) },
          { label: 'Dense accuracy', value: pct(snap.now.dense.accuracy) },
          { label: 'Computing time', value: duration(loop.ms) },
        ] : undefined}
      />
      {problems.length > 0 && <Note kind="bad">This network cannot be built. {problems[0].message.replace(/\.?$/, '.')} The last working network is still in use.</Note>}
      {loop.error && <Note kind="bad">{loop.error}</Note>}
      {snap && info && (
        <>
          <DigitPanel info={info} snap={snap} source={source} setSource={setSource} />
          <Curves snap={snap} cfg={good.current} />
          <Inside info={info} snap={snap} sel={sel} setSel={setWant} />
          <div className="w6 cnn-col">
            <TrainedKernels info={info} snap={snap} sel={sel} setSel={setWant} edit={(key, changes) => void loop.call('weights', [key, changes], true).catch(say)} undo={() => void loop.call('undo', [], true).catch(say)} />
            <Mistakes info={info} snap={snap} setSource={(s) => { setSource(s); document.querySelector('.cnn-digit')?.scrollIntoView({ block: 'center', behavior: 'smooth' }); }} />
          </div>
          <div className="w6 cnn-col">
            <Workbench info={info} snap={snap} />
            <ShiftTest info={info} snap={snap} call={loop.call} averaged={good.current.net.head === 'gap'} />
          </div>
          <LayerTable cfg={good.current} />
          <TestSet snap={snap} call={loop.call} />
        </>
      )}
    </Lab>
  );
}

function Curves({ snap, cfg }: { snap: CnnSnap; cfg: CnnConfig }) {
  const c = useColors();
  const [tab, setTab] = useState<'accuracy' | 'loss'>('accuracy');
  const p = useMemo(() => plan(cfg.net, cfg.size, cfg.denseWidth), [cfg]);
  const h = snap.history;
  const x = h.map((e) => e.epoch);
  const names = { cnn: `Convolutional, ${compact(p.info.totalParams)} parameters`, dense: `Dense, ${compact(p.denseInfo.totalParams)} parameters` };
  const after = h.slice(1).map((e) => e.val.cnn.accuracy).concat(h.slice(1).map((e) => e.val.dense.accuracy));
  const lo = after.length ? Math.max(0, Math.floor((Math.min(...after) - 0.03) * 10) / 10) : 0;
  const last = h[h.length - 1];
  const a = last.val.cnn.accuracy;
  const b = last.val.dense.accuracy;
  const noise = 1.96 * Math.hypot(se(a, 1000), se(b, 1000));
  const gap = Math.abs(a - b);
  return (
    <Panel w={6} title="Learning, side by side" note="Same images, same order, same optimizer and learning rate. Validation images are never trained on.">
      <Tabs label="Curve" value={tab} onChange={setTab} options={[{ value: 'accuracy', label: 'Validation accuracy' }, { value: 'loss', label: 'Loss' }]} />
      {tab === 'accuracy' ? (
        <LineChart
          series={(['cnn', 'dense'] as const).map((w, k) => ({ name: names[w], x: after.length ? x.slice(1) : x, y: (after.length ? h.slice(1) : h).map((e) => e.val[w].accuracy), color: c.cat[k], points: h.length < 16 }))}
          xLabel="Epoch" yLabel="Validation digits read correctly" height={235} yDomain={[lo, 1]} xDomain={[after.length ? 1 : 0, Math.max(cfg.epochs, last.epoch)]} format={(v) => pct(v)}
        />
      ) : (
        <LineChart
          series={(['cnn', 'dense'] as const).flatMap((w, k) => [
            { name: `${k ? 'Dense' : 'Convolutional'}, validation`, x, y: h.map((e) => e.val[w].loss), color: c.cat[k] },
            { name: `${k ? 'Dense' : 'Convolutional'}, training`, x: x.slice(1), y: h.slice(1).map((e) => e.train[w]), color: c.cat[k], dash: true },
          ])}
          xLabel="Epoch" yLabel="Cross-entropy, nats" height={235} logY xDomain={[0, Math.max(cfg.epochs, last.epoch)]} format={(v) => fmt(v)}
        />
      )}
      <p className="small muted" style={{ marginTop: 6 }}>
        {last.epoch === 0 ? 'Press Train. Both networks start from random weights and guess.'
          : gap > noise ? `The ${a > b ? 'convolutional' : 'dense'} network reads ${(gap * 100).toFixed(1)} percentage points more of the 1,000 validation digits. Chance alone explains gaps of up to about ${(noise * 100).toFixed(1)}.`
            : `The gap of ${(gap * 100).toFixed(1)} percentage points is within what chance explains on 1,000 digits, about ${(noise * 100).toFixed(1)}.`}
      </p>
    </Panel>
  );
}
