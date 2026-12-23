import { useEffect, useMemo, useState } from 'react';
import { toCsv } from '../data/csv';
import { describe, interventionNote, usePlayground } from '../store/playground';
import { Button, Modal, Note, Tabs, download, toast } from '../ui/controls';
import type { ExportJob } from './common';
import { kerasNotes, kerasUnsupported, toKeras } from './keras';
import { toPyTorch } from './pytorch';
import { toTypeScript } from './typescript';

type Kind = 'pytorch' | 'keras' | 'typescript' | 'json' | 'weights' | 'csv';
export const CONFIG_FORMAT = 'neurallab-config';

export function ExportDialog({ open, onClose }: { open: boolean; onClose(): void }) {
  const { config, info, history, frozen, ablated } = usePlayground();
  const [kind, setKind] = useState<Kind>('pytorch');
  const [weights, setWeights] = useState<{ text: string; epoch: number } | null>(null);
  // Read the weights each time they are asked for: the network may have moved on since the last look.
  useEffect(() => {
    setWeights(null);
    if (!open || kind !== 'weights' || !info) return;
    let current = true;
    void usePlayground.getState().getState().then((s) => { if (current && s) setWeights({ text: JSON.stringify(s.model), epoch: s.epoch }); });
    return () => { current = false; };
  }, [open, kind, info]);
  // Layers frozen by hand are frozen in the script too. Silenced units have no counterpart there.
  const graph = info && { ...info.graph, nodes: info.graph.nodes.map((n) => (frozen.includes(n.id) ? { ...n, frozen: true } : n)) };
  const silenced = info ? interventionNote(info.graph, { frozen: [], ablated }) : undefined;
  const job: ExportJob | null = info && graph ? { title: describe(config), cfg: config, graph, loss: info.loss, dataset: info.dataset } : null;
  const result = useMemo(() => {
    if (!open || !job) return { text: '', file: '', notes: [] as string[], error: '' };
    try {
      switch (kind) {
        case 'pytorch': return { text: toPyTorch(job), file: 'experiment.py', notes: ['Initial weights come from PyTorch’s generator unless you pass the exported weights file.'], error: '' };
        case 'keras': return { text: toKeras(job), file: 'experiment_keras.py', notes: kerasNotes(job), error: '' };
        case 'typescript': return { text: toTypeScript(job), file: 'experiment.ts', notes: ['Contains the engine itself, so the file is long and the numbers match exactly.'], error: '' };
        case 'json': return { text: JSON.stringify({ format: CONFIG_FORMAT, version: 1, config }, null, 2), file: 'neurallab-config.json', notes: ['Load it on the Experiments page to rebuild this experiment.'], error: '' };
        case 'csv': return {
          text: toCsv(['epoch', 'step', 'train_loss', 'validation_loss', info!.task === 'classification' ? 'train_accuracy' : 'train_rmse', info!.task === 'classification' ? 'validation_accuracy' : 'validation_rmse', 'gradient_norm', 'learning_rate', 'test_loss', 'test_metric'],
            history.map((h) => [h.epoch, h.step, h.train, h.val, h.trainMetric, h.valMetric, h.gradNorm, h.lr, h.test ?? '', h.testMetric ?? ''])), file: 'metrics.csv', notes: [], error: '',
        };
        case 'weights': return { text: weights?.text ?? '', file: 'weights.json', notes: [weights ? `Weights at epoch ${weights.epoch}.` : 'Reading the current weights…', 'Each entry lists its shape and row-major values. Dense kernels are [inputs, units].'], error: '' };
      }
    } catch (e) {
      const more = kind === 'keras' ? kerasUnsupported(info!.graph) : [];
      return { text: '', file: '', notes: [], error: `${(e as Error).message}${more.length > 1 ? ` Also not covered: ${more.slice(1).join(', ')}.` : ''}` };
    }
  }, [open, kind, config, info, history.length, weights, frozen]);

  const shown = result.text.length > 60000 ? `${result.text.slice(0, 60000)}\n… ${Math.round((result.text.length - 60000) / 1000)} KB more in the downloaded file` : result.text;
  return (
    <Modal open={open} title="Export this experiment" onClose={onClose}>
      <Tabs<Kind> label="Format" value={kind} onChange={setKind} options={[
        { value: 'pytorch', label: 'PyTorch' }, { value: 'keras', label: 'Keras' }, { value: 'typescript', label: 'TypeScript' }, { value: 'json', label: 'Configuration' }, { value: 'weights', label: 'Weights' }, { value: 'csv', label: 'Metrics' },
      ]} />
      {result.error ? <Note kind="warn">{result.error}</Note> : (
        <div className="stack tight">
          {silenced && kind !== 'csv' && <Note kind="warn">{silenced} This file does not include that. The network it describes has every unit switched on.</Note>}
          {result.notes.map((n) => <p key={n} className="small muted">{n}</p>)}
          <div className="row">
            <Button variant="primary" icon="down" disabled={!result.text} onClick={() => download(result.file, result.text)}>Download {result.file}</Button>
            <Button disabled={!result.text} onClick={() => navigator.clipboard.writeText(result.text).then(() => toast('Copied.'), () => toast('The browser blocked the clipboard. Use Download.'))}>Copy</Button>
          </div>
          <pre className="code" tabIndex={0}>{shown}</pre>
        </div>
      )}
    </Modal>
  );
}
