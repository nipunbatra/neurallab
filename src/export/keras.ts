import { analyzeGraph, type GraphSpec, type NodeSpec } from '../nn/layers';
import { pyId, pythonData, pythonSchedule, type ExportJob } from './common';

const ACT: Record<string, string> = {
  linear: '"linear"', relu: '"relu"', leakyRelu: 'lambda t: keras.activations.leaky_relu(t, 0.01)', elu: '"elu"', // Written out, because TensorFlow's own exact GELU rounds √2 to 32 bits.
  gelu: 'lambda t: 0.5 * t * (1 + keras.ops.erf(t / 2**0.5))',
  silu: '"silu"', tanh: '"tanh"', sigmoid: '"sigmoid"', softplus: '"softplus"', sin: 'keras.ops.sin',
};

function initializer(n: NodeSpec): string {
  const s = n.initScale ?? 1;
  const vs = (scale: number, mode: string, dist: string) => `keras.initializers.VarianceScaling(${scale}, "${mode}", "${dist}")`;
  switch (n.init ?? 'glorotUniform') {
    case 'glorotUniform': return s === 1 ? '"glorot_uniform"' : vs(s * s, 'fan_avg', 'uniform');
    case 'glorotNormal': return vs(s * s, 'fan_avg', 'untruncated_normal');
    case 'heUniform': return vs(2 * s * s, 'fan_in', 'uniform');
    case 'heNormal': return vs(2 * s * s, 'fan_in', 'untruncated_normal');
    case 'lecunNormal': return vs(s * s, 'fan_in', 'untruncated_normal');
    case 'orthogonal': return `keras.initializers.Orthogonal(${s})`;
    case 'normal': return `keras.initializers.RandomNormal(0.0, ${s})`;
    case 'zeros': return '"zeros"';
  }
}

const KERAS_UNSUPPORTED = new Set(['posenc', 'transformer', 'attention']);

export const kerasUnsupported = (g: GraphSpec): string[] => [
  ...new Set(g.nodes.filter((n) => KERAS_UNSUPPORTED.has(n.type)).map((n) => ({ posenc: 'position encodings', transformer: 'Transformer blocks', attention: 'attention layers' })[n.type as 'posenc'])),
  ...(g.nodes.some((n) => n.type === 'rnn' && n.cell === 'lstm') ? ['LSTM weight import (Keras keeps one bias vector where NeuralLab keeps two)'] : []),
];

export function kerasModel(g: GraphSpec, reg = '', augment = 0): { code: string; load: string } {
  const a = analyzeGraph(g);
  const L: string[] = [];
  const load: string[] = [];
  const set = (id: string, parts: string[]) => load.push(`    model.get_layer("${id}").set_weights([${parts.join(', ')}])`);
  for (const n of a.order) {
    const id = pyId(n.id);
    const x = n.inputs.map(pyId);
    const t = n.frozen ? ', trainable=False' : '';
    const call = (e: string, name = true) => L.push(`${id} = ${e.replace(/\)$/, `${name ? `${/\($/.test(e.slice(0, -1)) ? '' : ', '}name="${id}"${t}` : ''})`)}(${x[0]})`);
    const w = (k: string) => `W("${n.id}/${k}")`;
    switch (n.type) {
      case 'input': L.push(`inputs = ${id} = keras.Input([${n.shape!.join(', ')}])`);
        if (augment > 0) L.push(`${id} = layers.GaussianNoise(${augment})(${id})  # input jitter, active only during training`);
        break;
      case 'dense':
        call(`layers.Dense(${n.units}, activation=${ACT[n.activation ?? 'linear']}, use_bias=${n.useBias === false ? 'False' : 'True'}, kernel_initializer=${initializer(n)}${reg})`);
        set(id, n.useBias === false ? [w('W')] : [w('W'), w('b')]);
        break;
      case 'conv2d':
        call(`layers.Conv2D(${n.filters}, ${n.kernel}, strides=${n.stride}, padding="${n.padding}", activation=${ACT[n.activation ?? 'linear']}, use_bias=${n.useBias === false ? 'False' : 'True'}, kernel_initializer=${initializer(n)}${reg})`);
        set(id, n.useBias === false ? [w('W')] : [w('W'), w('b')]);
        break;
      case 'maxpool': case 'avgpool': call(`layers.${n.type === 'maxpool' ? 'Max' : 'Average'}Pooling2D(${n.size}, strides=${n.stride ?? n.size}, padding="${n.padding ?? 'valid'}")`); break;
      case 'globalavgpool': call('layers.GlobalAveragePooling2D()'); break;
      case 'flatten': call('layers.Flatten()'); break;
      case 'activation': call(`layers.Activation(${ACT[n.activation ?? 'linear']})`); break;
      case 'dropout': call(`layers.Dropout(${n.rate})`); break;
      case 'batchnorm': call('layers.BatchNormalization(momentum=0.9, epsilon=1e-5)'); set(id, [w('gamma'), w('beta'), `B("${n.id}/mean")`, `B("${n.id}/var")`]); break;
      case 'layernorm': call('layers.LayerNormalization(epsilon=1e-5)'); set(id, [w('gamma'), w('beta')]); break;
      case 'add': L.push(`${id} = layers.Add(name="${id}")([${x.join(', ')}])`); break;
      case 'concat': L.push(`${id} = layers.Concatenate(name="${id}")([${x.join(', ')}])`); break;
      case 'embedding': call(`layers.Embedding(${n.vocab}, ${n.dim}, embeddings_initializer=keras.initializers.RandomNormal(0.0, 0.1))`); set(id, [w('E')]); break;
      case 'rnn': {
        const cls = { rnn: 'SimpleRNN', gru: 'GRU', lstm: 'LSTM' }[n.cell!];
        if (n.cell === 'lstm') throw new Error('Keras LSTM layers keep one bias vector where NeuralLab keeps two, so this model cannot be exported faithfully. Use the PyTorch export.');
        // Glorot limits for each gate on its own. Keras would count all three gates of a GRU as one wide layer.
        const D = a.nodes[n.id].inShapes[0].at(-1)!;
        const glorot = (from: number) => n.cell === 'rnn' ? '"glorot_uniform"' : `keras.initializers.VarianceScaling(${from + 3 * n.units!} / ${from + n.units!}, "fan_avg", "uniform")`;
        call(`layers.${cls}(${n.units}, return_sequences=${n.returnSequences ? 'True' : 'False'}, kernel_initializer=${glorot(D)}, recurrent_initializer=${glorot(n.units!)})`);
        if (n.cell === 'rnn') set(id, [w('W'), w('U'), `${w('b')} + ${w('c')}`]);
        else {
          // Keras orders the GRU gates update, reset, candidate; NeuralLab follows PyTorch: reset, update, candidate.
          const u = n.units!;
          const p = (k: string) => `np.concatenate([${w(k)}[..., ${u}:${2 * u}], ${w(k)}[..., :${u}], ${w(k)}[..., ${2 * u}:]], -1)`;
          set(id, [p('W'), p('U'), `np.stack([${p('b')}, ${p('c')}])`]);
        }
        break;
      }
      case 'seqpool': L.push(n.pool === 'last' ? `${id} = layers.Lambda(lambda t: t[:, -1], name="${id}")(${x[0]})` : `${id} = layers.GlobalAveragePooling1D(name="${id}")(${x[0]})`); break;
      default: throw new Error(`The Keras export does not cover ${kerasUnsupported(g)[0]}. Use the PyTorch export.`);
    }
  }
  return {
    code: `${L.join('\n')}\nmodel = keras.Model(inputs, ${pyId(g.output)})`,
    load: `def load_weights(model, path):
    """Loads a weights file exported from NeuralLab."""
    state = json.load(open(path))
    W = lambda k: np.array(state["params"][k]["data"]).reshape(state["params"][k]["shape"])
    B = lambda k: np.array(state["buffers"][k])
${load.join('\n') || '    pass'}`,
  };
}

export function toKeras(job: ExportJob): string {
  const { cfg, graph, loss, dataset: ds } = job;
  const t = cfg.train;
  const o = t.optimizer;
  const cls = ds.task === 'classification';
  // Keras' L2(c) adds c·‖w‖², whose gradient is 2c·w; our decay adds λ·w.
  const coupled = o.kind !== 'adamw' && o.weightDecay > 0 ? o.weightDecay / 2 : 0;
  const reg = t.l1 > 0 || coupled ? `, kernel_regularizer=keras.regularizers.L1L2(l1=${t.l1}, l2=${coupled})` : '';
  const m = kerasModel(graph, reg, t.augment);
  const clip = t.clip === 'norm' ? `, global_clipnorm=${t.clipLimit}` : t.clip === 'value' ? `, clipvalue=${t.clipLimit}` : '';
  const optim: Record<string, string> = {
    sgd: `keras.optimizers.SGD(rate${clip})`, momentum: `keras.optimizers.SGD(rate, momentum=${o.momentum}${clip})`, nesterov: `keras.optimizers.SGD(rate, momentum=${o.momentum}, nesterov=True${clip})`,
    rmsprop: `keras.optimizers.RMSprop(rate, rho=${o.beta2}, epsilon=${o.eps ** 2}${clip})`, adam: `keras.optimizers.Adam(rate, ${o.beta1}, ${o.beta2}, ${o.eps}${clip})`,
    adamw: `keras.optimizers.AdamW(rate, weight_decay=${o.weightDecay}, beta_1=${o.beta1}, beta_2=${o.beta2}, epsilon=${o.eps}${clip})`,
  };
  const lossPy: Record<string, string> = {
    binaryCrossEntropy: 'keras.losses.BinaryCrossentropy(from_logits=True)', crossEntropy: 'keras.losses.SparseCategoricalCrossentropy(from_logits=True)',
    mse: 'keras.losses.MeanSquaredError()', huber: 'keras.losses.Huber(1.0)', gaussianNLL: 'gaussian_nll',
  };
  const notes = kerasNotes(job);
  const metric = loss === 'binaryCrossEntropy' ? 'keras.metrics.BinaryAccuracy("accuracy", threshold=0.0)' : cls ? 'keras.metrics.SparseCategoricalAccuracy("accuracy")' : loss === 'gaussianNLL' ? '' : 'keras.metrics.RootMeanSquaredError("rmse")';
  return `"""${job.title}

Exported from NeuralLab for Keras 3 (TensorFlow backend). Same data,
architecture, loss and optimizer as the browser experiment; initialization and
shuffling use Keras' random generator. To start from the browser's weights:

    python experiment_keras.py [weights.json]
${notes.length ? `\nKnown differences from the browser run:\n${notes.map((n) => foldText(`- ${n}`)).join('\n')}\n` : ''}"""
import json
import math
import sys

import keras
import numpy as np
import tensorflow as tf
from keras import layers

keras.config.set_floatx("float64")  # the browser engine uses 64-bit floats
keras.utils.set_random_seed(${cfg.seed})

${pythonData(job)}


${pythonSchedule(t.schedule)}


EPOCHS, BATCH, LR = ${t.epochs}, ${t.batchSize}, ${o.lr}
data = [(Z[split == s], y[split == s].reshape(-1, 1)) for s in range(3)]
(Xtr, ytr), (Xva, yva), (Xte, yte) = data
steps = math.ceil(len(Xtr) / BATCH)
# One learning rate per step, evaluated from the same formula the browser uses.
table = tf.constant([LR * lr_factor(e + b * BATCH / len(Xtr), EPOCHS) for e in range(EPOCHS) for b in range(steps)], tf.float64)


class Rate(keras.optimizers.schedules.LearningRateSchedule):
    def __call__(self, step):
        return tf.gather(table, tf.minimum(tf.cast(step, tf.int32), len(table) - 1))


rate = Rate()
${loss === 'gaussianNLL' ? `

def gaussian_nll(y, out):
    mean, logvar = out[:, :1], out[:, 1:]
    return keras.ops.mean(0.5 * (math.log(2 * math.pi) + logvar + (y - mean) ** 2 * keras.ops.exp(-logvar)))

` : ''}
${m.code}


${m.load}


if __name__ == "__main__":
    if len(sys.argv) > 1:
        load_weights(model, sys.argv[1])
    optimizer = ${optim[o.kind]}
${o.kind === 'adamw' ? '    optimizer.exclude_from_weight_decay(var_names=["bias", "gamma", "beta"])\n' : ''}    model.compile(optimizer, loss=${lossPy[loss]}, metrics=[${metric}])
    model.summary()
    model.fit(
        Xtr, ytr, batch_size=BATCH, epochs=EPOCHS, verbose=0, validation_data=(Xva, yva) if len(Xva) else None,
        callbacks=[${t.earlyStopping ? `keras.callbacks.EarlyStopping("val_loss", min_delta=1e-6, patience=${t.patience}, restore_best_weights=True)` : ''}],
    )
    for name, (A, b) in zip(["train", "validation", "test"], data):
        if len(A):
            print(name, model.evaluate(A, b, verbose=0, return_dict=True))
`;
}

const foldText = (t: string, width = 78): string => t.split(' ').reduce((lines, w) => {
  if (`${lines[lines.length - 1]} ${w}`.trim().length > width) lines.push(`  ${w}`);
  else lines[lines.length - 1] = `${lines[lines.length - 1]}${lines[lines.length - 1] ? ' ' : ''}${w}`;
  return lines;
}, ['']).join('\n');

export function kerasNotes(job: ExportJob): string[] {
  const o = job.cfg.train.optimizer;
  const n: string[] = [];
  if (o.kind === 'rmsprop') n.push('Keras puts epsilon inside the square root of RMSProp, where NeuralLab and PyTorch add it outside. The export squares it to compensate; what remains matters only for gradients near epsilon.');
  if (o.kind === 'adam' || o.kind === 'adamw') n.push('Keras applies Adam’s bias correction to epsilon as well, so steps with tiny gradients differ slightly.');
  if ((o.kind === 'momentum' || o.kind === 'nesterov') && job.cfg.train.schedule !== 'constant') n.push('Keras folds the learning rate into the momentum buffer, so a changing schedule gives slightly different steps.');
  if (job.graph.nodes.some((q) => q.type === 'batchnorm')) n.push('Keras averages the plain batch variance for later predictions; NeuralLab and PyTorch average the unbiased one, larger by n / (n - 1). With small batches the predictions differ visibly.');
  if (o.kind !== 'adamw' && o.weightDecay > 0 && job.cfg.train.clip !== 'none') n.push('Keras clips the weight decay together with the gradient; NeuralLab and PyTorch add the decay after clipping. While clipping is active, the runs drift apart.');
  if (o.weightDecay > 0 || job.cfg.train.l1 > 0) n.push('Keras reports the penalty as part of the loss; NeuralLab reports the data loss alone.');
  return n;
}
