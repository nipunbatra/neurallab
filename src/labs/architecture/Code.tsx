import { useMemo, useState } from 'react';
import { kerasModel, kerasUnsupported } from '../../export/keras';
import { torchModule } from '../../export/pytorch';
import type { GraphSpec } from '../../nn/layers';
import { Button, Modal, Note, Tabs, download, toast } from '../../ui/controls';

type Kind = 'pytorch' | 'keras' | 'json';
export const GRAPH_FORMAT = 'neurallab-architecture';

export function modelCode(kind: Kind, g: GraphSpec, task: string): string {
  if (kind === 'json') return JSON.stringify({ format: GRAPH_FORMAT, version: 1, task, graph: g }, null, 2);
  if (kind === 'keras') {
    const m = kerasModel(g);
    return `import json\n\nimport keras\nimport numpy as np\nfrom keras import layers\n\n\n${m.code}\n\n\n${m.load}\n\n\nif __name__ == "__main__":\n    model.summary()\n`;
  }
  const m = torchModule(g);
  return `import json\nimport math\n\nimport torch\nimport torch.nn as nn\nimport torch.nn.functional as F\n\n\n${m.helpers.length ? `${m.helpers.join('\n\n\n')}\n\n\n` : ''}${m.code}\n\n\n${m.load}\n\n\nif __name__ == "__main__":\n    model = Net()\n    print(model)\n    print(sum(p.numel() for p in model.parameters()), "parameters")\n`;
}

export function CodeDialog({ open, onClose, graph, task, weights }: { open: boolean; onClose(): void; graph: GraphSpec; task: string; weights(): Promise<unknown> }) {
  const [kind, setKind] = useState<Kind>('pytorch');
  const r = useMemo(() => {
    if (!open) return { code: '', error: '' };
    try { return { code: modelCode(kind, graph, task), error: '' }; } catch (e) {
      const more = kind === 'keras' ? kerasUnsupported(graph).slice(1) : [];
      return { code: '', error: `${(e as Error).message}${more.length ? ` Also not covered: ${more.join(', ')}.` : ''}` };
    }
  }, [open, kind, graph, task]);
  const file = { pytorch: 'model.py', keras: 'model_keras.py', json: 'architecture.json' }[kind];
  return (
    <Modal open={open} title="Export this network" onClose={onClose}>
      <Tabs<Kind> label="Format" value={kind} onChange={setKind} options={[{ value: 'pytorch', label: 'PyTorch' }, { value: 'keras', label: 'Keras' }, { value: 'json', label: 'NeuralLab file' }]} />
      {r.error ? <Note kind="warn">{r.error}</Note> : <div className="stack tight">
        <p className="small muted">{kind === 'json' ? 'Open it again on this page with “Open a file”.' : 'The model only. For table data, open the network in the playground to export a complete training script.'}</p>
        <div className="row tight">
          <Button variant="primary" icon="down" onClick={() => download(file, r.code)}>Download {file}</Button>
          <Button onClick={() => navigator.clipboard.writeText(r.code).then(() => toast('Copied.'), () => toast('The browser blocked the clipboard. Use Download.'))}>Copy</Button>
          {kind !== 'json' && <Button onClick={async () => download('weights.json', JSON.stringify(await weights()), 'application/json')}>Download the current weights</Button>}
        </div>
        <pre className="code" tabIndex={0}>{r.code}</pre>
      </div>}
    </Modal>
  );
}
