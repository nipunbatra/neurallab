import { analyzeGraph, type GraphSpec, type NodeSpec } from '../nn/layers';
import { pyId, pythonData, pythonSchedule, type ExportJob } from './common';

const ACT: Record<string, (x: string) => string> = {
  linear: (x) => x, relu: (x) => `F.relu(${x})`, leakyRelu: (x) => `F.leaky_relu(${x}, 0.01)`, elu: (x) => `F.elu(${x})`, gelu: (x) => `F.gelu(${x})`,
  silu: (x) => `F.silu(${x})`, tanh: (x) => `torch.tanh(${x})`, sigmoid: (x) => `torch.sigmoid(${x})`, softplus: (x) => `F.softplus(${x})`, sin: (x) => `torch.sin(${x})`,
};
const LAMBDA: Record<string, string> = Object.fromEntries(Object.entries(ACT).map(([k, f]) => [k, `lambda t: ${f('t')}`]));

const py = (b: boolean | undefined) => (b === false ? 'False' : 'True');

function init(n: NodeSpec, w: string): string {
  const s = n.initScale ?? 1;
  const call: Record<string, string> = {
    glorotUniform: `nn.init.xavier_uniform_(${w})`, glorotNormal: `nn.init.xavier_normal_(${w})`,
    heUniform: `nn.init.kaiming_uniform_(${w}, nonlinearity="relu")`, heNormal: `nn.init.kaiming_normal_(${w}, nonlinearity="relu")`,
    lecunNormal: `nn.init.normal_(${w}, 0.0, ${w}[0].numel() ** -0.5)`, orthogonal: `nn.init.orthogonal_(${w})`,
    normal: `nn.init.normal_(${w}, 0.0, 1.0)`, zeros: `nn.init.zeros_(${w})`,
  };
  return `${call[n.init ?? 'glorotUniform']}${s === 1 ? '' : `\n        ${w}.data.mul_(${s})`}`;
}

const HELPERS = {
  same: `def same_pad(x, k, s):
    """TensorFlow-style SAME padding for an NCHW image; any odd pixel goes to the bottom and right."""
    def side(n):
        total = max((math.ceil(n / s) - 1) * s + k - n, 0)
        return total // 2, total - total // 2
    (t, b), (l, r) = side(x.shape[2]), side(x.shape[3])
    return F.pad(x, (l, r, t, b))`,
  glorot: `def glorot(layer):
    """NeuralLab's start for attention and feed-forward weights: Glorot uniform, zero bias."""
    nn.init.xavier_uniform_(layer.weight)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer`,
  attention: `class SelfAttention(nn.Module):
    def __init__(self, dim, heads, causal, bias=True):
        super().__init__()
        self.heads, self.causal = heads, causal
        self.q, self.k, self.v, self.o = (glorot(nn.Linear(dim, dim, bias=bias)) for _ in range(4))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = (f(x).view(B, T, self.heads, D // self.heads).transpose(1, 2) for f in (self.q, self.k, self.v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(D // self.heads)
        if self.causal:
            mask = torch.ones(T, T, dtype=torch.bool, device=x.device).triu(1)
            scores = scores.masked_fill(mask, float("-inf"))
        return self.o((scores.softmax(-1) @ v).transpose(1, 2).reshape(B, T, D))`,
  block: `class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, ff, causal, act, norm_first, dropout, bias=True):
        super().__init__()
        self.attn = SelfAttention(dim, heads, causal, bias)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.w1, self.w2 = glorot(nn.Linear(dim, ff)), glorot(nn.Linear(ff, dim))
        self.act, self.norm_first, self.drop = act, norm_first, nn.Dropout(dropout)

    def forward(self, x):
        ffn = lambda t: self.w2(self.act(self.w1(t)))
        if self.norm_first:
            x = x + self.drop(self.attn(self.norm1(x)))
            return x + self.drop(ffn(self.norm2(x)))
        x = self.norm1(x + self.drop(self.attn(x)))
        return self.norm2(x + self.drop(ffn(x)))`,
  sinusoid: `def sinusoidal(T, D):
    t = torch.arange(T, dtype=torch.get_default_dtype())[:, None]
    i = torch.arange(D)
    angle = t * 10000.0 ** (-(2 * (i // 2)) / D)
    return torch.where(i % 2 == 0, angle.sin(), angle.cos())`,
};

/** nn.Module source for any graph. Images enter as [batch, height, width, channels], as in the browser. */
export function torchModule(g: GraphSpec, name = 'Net'): { helpers: string[]; code: string; load: string } {
  const a = analyzeGraph(g);
  const helpers = new Set<string>();
  const def: string[] = [];
  const fwd: string[] = [];
  const load: string[] = [];
  const frozen: string[] = [];
  const copy = (target: string, key: string, t = '') => load.push(`    model.${target}.data.copy_(tensor("${key}")${t})`);
  for (const n of a.order) {
    const id = pyId(n.id);
    const x = n.inputs.map(pyId);
    const inS = a.nodes[n.id].inShapes[0];
    const D = inS?.at(-1);
    const put = (e: string) => fwd.push(`${id} = ${e}`);
    const linear = (attr: string, w: string, b: string) => {
      copy(`${attr}.weight`, `${n.id}/${w}`, '.T');
      if (a.nodes[n.id].params.some((p) => p.name === b)) copy(`${attr}.bias`, `${n.id}/${b}`);
    };
    switch (n.type) {
      case 'input': fwd.push(`${id} = inputs`); break;
      case 'dense':
        def.push(`self.${id} = nn.Linear(${D}, ${n.units}, bias=${py(n.useBias)})`, init(n, `self.${id}.weight`));
        if (n.useBias !== false) def.push(`nn.init.zeros_(self.${id}.bias)`);
        linear(id, 'W', 'b');
        put(ACT[n.activation ?? 'linear'](`self.${id}(${x[0]})`));
        break;
      case 'conv2d':
        def.push(`self.${id} = nn.Conv2d(${D}, ${n.filters}, ${n.kernel}, stride=${n.stride}, bias=${py(n.useBias)})`, init(n, `self.${id}.weight`));
        if (n.useBias !== false) def.push(`nn.init.zeros_(self.${id}.bias)`);
        copy(`${id}.weight`, `${n.id}/W`, '.permute(3, 2, 0, 1)');
        if (n.useBias !== false) copy(`${id}.bias`, `${n.id}/b`);
        if (n.padding === 'same') helpers.add('same');
        put(ACT[n.activation ?? 'linear'](`self.${id}(${n.padding === 'same' ? `same_pad(${x[0]}.permute(0, 3, 1, 2), ${n.kernel}, ${n.stride})` : `${x[0]}.permute(0, 3, 1, 2)`}).permute(0, 2, 3, 1)`));
        break;
      case 'maxpool': case 'avgpool': {
        if (n.padding === 'same') throw new Error('SAME-padded pooling has no exact PyTorch equivalent. Use valid padding to export.');
        put(`F.${n.type === 'maxpool' ? 'max' : 'avg'}_pool2d(${x[0]}.permute(0, 3, 1, 2), ${n.size}, ${n.stride ?? n.size}).permute(0, 2, 3, 1)`);
        break;
      }
      case 'globalavgpool': put(`${x[0]}.mean(dim=(1, 2))`); break;
      case 'flatten': put(`${x[0]}.flatten(1)`); break;
      case 'activation': put(ACT[n.activation ?? 'linear'](x[0])); break;
      case 'dropout': put(`F.dropout(${x[0]}, ${n.rate}, self.training)`); break;
      case 'batchnorm':
        def.push(`self.${id} = nn.BatchNorm1d(${D})`);
        copy(`${id}.weight`, `${n.id}/gamma`); copy(`${id}.bias`, `${n.id}/beta`);
        load.push(`    model.${id}.running_mean.copy_(buffer("${n.id}/mean"))`, `    model.${id}.running_var.copy_(buffer("${n.id}/var"))`);
        put(inS.length === 1 ? `self.${id}(${x[0]})` : `self.${id}(${x[0]}.reshape(-1, ${D})).view_as(${x[0]})`);
        break;
      case 'layernorm':
        def.push(`self.${id} = nn.LayerNorm(${D}, eps=1e-5)`);
        copy(`${id}.weight`, `${n.id}/gamma`); copy(`${id}.bias`, `${n.id}/beta`);
        put(`self.${id}(${x[0]})`);
        break;
      case 'add': put(x.join(' + ')); break;
      case 'concat': put(`torch.cat([${x.join(', ')}], dim=-1)`); break;
      case 'embedding':
        def.push(`self.${id} = nn.Embedding(${n.vocab}, ${n.dim})`, `nn.init.normal_(self.${id}.weight, 0.0, 0.1)`);
        copy(`${id}.weight`, `${n.id}/E`);
        put(`self.${id}(${x[0]}.long())`);
        break;
      case 'posenc':
        if (n.posKind === 'sinusoidal') { helpers.add('sinusoid'); put(`${x[0]} + sinusoidal(${x[0]}.shape[1], ${D}).to(${x[0]})`); } else {
          def.push(`self.${id} = nn.Parameter(torch.randn(${inS[0]}, ${D}) * 0.1)`);
          copy(id, `${n.id}/P`);
          put(`${x[0]} + self.${id}[:${x[0]}.shape[1]]`);
        }
        break;
      case 'rnn':
        def.push(`self.${id} = nn.${n.cell!.toUpperCase()}(${D}, ${n.units}, batch_first=True)`, ...['weight_ih_l0', 'weight_hh_l0'].map((w) => n.cell === 'rnn' ? `nn.init.xavier_uniform_(self.${id}.${w})` : `for w in self.${id}.${w}.data.chunk(${n.cell === 'gru' ? 3 : 4}): nn.init.xavier_uniform_(w)  # one start per gate`), `nn.init.zeros_(self.${id}.bias_ih_l0)`, `nn.init.zeros_(self.${id}.bias_hh_l0)`);
        copy(`${id}.weight_ih_l0`, `${n.id}/W`, '.T'); copy(`${id}.weight_hh_l0`, `${n.id}/U`, '.T'); copy(`${id}.bias_ih_l0`, `${n.id}/b`); copy(`${id}.bias_hh_l0`, `${n.id}/c`);
        put(`self.${id}(${x[0]})[0]${n.returnSequences ? '' : '[:, -1]'}`);
        break;
      case 'attention':
        helpers.add('glorot'); helpers.add('attention');
        def.push(`self.${id} = SelfAttention(${D}, ${n.heads}, causal=${n.causal ? 'True' : 'False'}, bias=${py(n.useBias)})`);
        for (const k of 'qkvo') linear(`${id}.${k}`, `W${k}`, `b${k}`);
        put(`self.${id}(${x[0]})`);
        break;
      case 'transformer':
        helpers.add('glorot'); helpers.add('attention'); helpers.add('block');
        def.push(`self.${id} = TransformerBlock(${D}, ${n.heads}, ${n.ff}, ${n.causal ? 'True' : 'False'}, ${LAMBDA[n.activation ?? 'gelu']}, ${n.normFirst === false ? 'False' : 'True'}, ${n.rate ?? 0}, bias=${py(n.useBias)})`);
        for (const k of 'qkvo') linear(`${id}.attn.${k}`, `W${k}`, `b${k}`);
        for (const k of [1, 2]) { copy(`${id}.norm${k}.weight`, `${n.id}/gamma${k}`); copy(`${id}.norm${k}.bias`, `${n.id}/beta${k}`); linear(`${id}.w${k}`, `W${k}`, `b${k}`); }
        put(`self.${id}(${x[0]})`);
        break;
      case 'seqpool': put(n.pool === 'last' ? `${x[0]}[:, -1]` : `${x[0]}.mean(1)`); break;
    }
    if (n.frozen && a.nodes[n.id].params.length) frozen.push(`for p in self.${id}.parameters(): p.requires_grad_(False)`);
  }
  return {
    helpers: (['same', 'sinusoid', 'glorot', 'attention', 'block'] as const).filter((h) => helpers.has(h)).map((h) => HELPERS[h]),
    code: `class ${name}(nn.Module):
    def __init__(self):
        super().__init__()
${[...def, ...frozen].map((l) => `        ${l}`).join('\n') || '        pass'}

    def forward(self, inputs):
${fwd.map((l) => `        ${l}`).join('\n')}
        return ${pyId(g.output)}`,
    load: `def load_weights(model, path):
    """Loads a weights file exported from NeuralLab."""
    state = json.load(open(path))
    tensor = lambda k: torch.tensor(state["params"][k]["data"]).view(state["params"][k]["shape"])
    buffer = lambda k: torch.tensor(state["buffers"][k])
${load.join('\n') || '    pass'}`,
  };
}

export function toPyTorch(job: ExportJob): string {
  const { cfg, graph, loss, dataset: ds } = job;
  const m = torchModule(graph);
  const t = cfg.train;
  const o = t.optimizer;
  const cls = ds.task === 'classification';
  const optim: Record<string, string> = {
    sgd: `torch.optim.SGD(groups, lr=LR)`, momentum: `torch.optim.SGD(groups, lr=LR, momentum=${o.momentum})`,
    nesterov: `torch.optim.SGD(groups, lr=LR, momentum=${o.momentum}, nesterov=True)`, rmsprop: `torch.optim.RMSprop(groups, lr=LR, alpha=${o.beta2}, eps=${o.eps})`,
    adam: `torch.optim.Adam(groups, lr=LR, betas=(${o.beta1}, ${o.beta2}), eps=${o.eps})`, adamw: `torch.optim.AdamW(groups, lr=LR, betas=(${o.beta1}, ${o.beta2}), eps=${o.eps})`,
  };
  const lossPy: Record<string, string> = {
    binaryCrossEntropy: 'F.binary_cross_entropy_with_logits(out[:, 0], y)', crossEntropy: 'F.cross_entropy(out, y.long())', mse: 'F.mse_loss(out[:, 0], y)',
    huber: 'F.huber_loss(out[:, 0], y)', gaussianNLL: 'F.gaussian_nll_loss(out[:, 0], y, out[:, 1].exp(), full=True, eps=0)',
  };
  const metric = loss === 'binaryCrossEntropy' ? '((out[:, 0] > 0) == (y > 0.5)).double().mean().item()' : cls ? '(out.argmax(1) == y).double().mean().item()' : 'F.mse_loss(out[:, 0], y).sqrt().item()';
  return `"""${job.title}

Exported from NeuralLab. Same data, architecture, loss and optimizer as the
browser experiment. Weight initialization and shuffling use PyTorch's random
generator, so individual runs differ in detail; pass a weights file exported
from the browser to start from identical parameters:

    python experiment.py [weights.json]
"""
import json
import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)  # the browser engine uses 64-bit floats
torch.manual_seed(${cfg.seed})

${pythonData(job)}

${m.helpers.length ? `\n${m.helpers.join('\n\n\n')}\n\n` : ''}
${m.code}


${m.load}


def loss_fn(out, y):
    return ${lossPy[loss]}


def ${cls ? 'accuracy' : 'rmse'}(out, y):
    return ${metric}


${pythonSchedule(t.schedule)}


EPOCHS, BATCH, LR = ${t.epochs}, ${t.batchSize}, ${o.lr}

if __name__ == "__main__":
    data = [(torch.tensor(Z[split == s]), torch.tensor(y[split == s], dtype=torch.get_default_dtype())) for s in range(3)]
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data
    model = Net()
    if len(sys.argv) > 1:
        load_weights(model, sys.argv[1])
    trainable = [p for p in model.parameters() if p.requires_grad]
    # Decay applies to weight matrices only, never to biases or normalization gains.
    groups = [
        {"params": [p for p in trainable if p.dim() > 1], "weight_decay": ${o.weightDecay}},
        {"params": [p for p in trainable if p.dim() <= 1], "weight_decay": 0.0},
    ]
    opt = ${optim[o.kind]}
${t.earlyStopping ? '    best, best_epoch, best_state = float("inf"), 0, None\n' : ''}    for epoch in range(EPOCHS):
        model.train()
        order = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), BATCH):
            idx = order[i : i + BATCH]
            for g in opt.param_groups:
                g["lr"] = LR * lr_factor(epoch + i / len(Xtr), EPOCHS)
            opt.zero_grad()
${(t.augment ?? 0) > 0 ? `            xb = Xtr[idx]
            xb = xb + ${t.augment} * torch.randn_like(xb)  # input jitter, fresh every time
            loss = loss_fn(model(xb), ytr[idx])` : '            loss = loss_fn(model(Xtr[idx]), ytr[idx])'}
${t.l1 > 0 ? `            loss = loss + ${t.l1} * sum(p.abs().sum() for p in trainable if p.dim() > 1)\n` : ''}            loss.backward()
${t.clip === 'norm' ? `            nn.utils.clip_grad_norm_(trainable, ${t.clipLimit})\n` : t.clip === 'value' ? `            nn.utils.clip_grad_value_(trainable, ${t.clipLimit})\n` : ''}            opt.step()
        model.eval()
        with torch.no_grad():
            tr = loss_fn(model(Xtr), ytr).item()
            va = loss_fn(model(Xva), yva).item() if len(Xva) else float("nan")
${t.earlyStopping ? `        if va < best - 1e-6:
            best, best_epoch, best_state = va, epoch, {k: v.clone() for k, v in model.state_dict().items()}
        elif best_state is not None and epoch - best_epoch >= ${t.patience}:
            print(f"stopped early at epoch {epoch + 1}, restoring epoch {best_epoch + 1}")
            model.load_state_dict(best_state)
            break
` : ''}        if (epoch + 1) % max(1, EPOCHS // 10) == 0:
            print(f"epoch {epoch + 1:4d}  train loss {tr:.4f}  validation loss {va:.4f}")
    model.eval()
    with torch.no_grad():
        for name, (A, b) in zip(["train", "validation", "test"], data):
            if len(A):
                out = model(A)
                print(f"{name:10s} loss {loss_fn(out, b).item():.4f}  ${cls ? 'accuracy' : 'rmse'} {${cls ? 'accuracy' : 'rmse'}(out, b):.4f}")
`;
}
