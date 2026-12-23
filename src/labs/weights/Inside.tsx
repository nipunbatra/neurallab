import { useMemo, useState } from 'react';
import { Histogram, LineChart } from '../../ui/charts';
import { Check, Group, Lab, Note, Panel, Select } from '../../ui/controls';
import { fmt } from '../../ui/format';
import { Tex } from '../../ui/math';
import { Heatmap, ScaleKey } from '../../ui/plots';
import { useColors } from '../../ui/theme';
import { align } from '../../weights/align';
import { compatibility, spectrum, weightKeys } from '../../weights/ops';
import { Empty, Pick, useEntry } from './shared';
import { bench, describeEntry, type Entry } from './store';

const LEAD = 'Look at the numbers themselves: how large the weights are, how many directions each matrix really uses, and where two networks differ.';

export function Inside() {
  const A = useEntry('a');
  return A ? <Look A={A} /> : <Lab title="Inside the matrices" lead={LEAD}><Empty need="This page needs a trained network." /></Lab>;
}

function hist(data: ArrayLike<number>, m: number, bins = 40) {
  const counts = new Float64Array(bins);
  for (let i = 0; i < data.length; i++) counts[Math.min(bins - 1, Math.max(0, Math.floor(((data[i] + m) / (2 * m)) * bins)))]++;
  return counts;
}

function Look({ A }: { A: Entry }) {
  const c = useColors();
  const B = useEntry('b');
  const keys = useMemo(() => weightKeys(A.state), [A]);
  const [pick, setPick] = useState(keys[Math.min(1, keys.length - 1)]);
  const [match, setMatch] = useState(false);
  const key = keys.includes(pick) ? pick : keys[0];
  const same = useMemo(() => !!B && !compatibility(describeEntry(A), describeEntry(B)).some((i) => i.level === 'block'), [A, B]);
  const al = useMemo(() => (B && same && match ? align(bench(A.config).info.graph, A.state, B.state, true) : null), [A, B, same, match]);
  const other = al?.state ?? B?.state;
  const pa = A.state.params[key];
  const pb = same ? other?.params[key] : undefined;
  const sa = useMemo(() => keys.map((k) => spectrum(k, A.state.params[k])), [A]);
  const sb = useMemo(() => (B ? weightKeys(B.state).map((k) => spectrum(k, B.state.params[k])) : []), [B]);
  const max = Math.max(1e-9, ...pa.data.map(Math.abs), ...(pb ? pb.data.map(Math.abs) : []));
  const diff = useMemo(() => (pb ? pa.data.map((v, i) => pb.data[i] - v) : null), [pa, pb]);
  const norm = (d: ArrayLike<number>) => Math.sqrt(Array.from(d).reduce((s, v) => s + v * v, 0));
  const heat = (d: ArrayLike<number>, label: string) => <Heatmap data={d} rows={pa.shape[0]} cols={pa.data.length / pa.shape[0]} max={max} maxCell={14} label={label} rowName={(i) => `from ${i + 1}`} colName={(j) => `to ${j + 1}`} />;
  const cur = sa[keys.indexOf(key)];
  const curB = sb.find((s) => s.key === key);
  return (
    <Lab
      title="Inside the matrices" lead={LEAD}
      controls={<Group title="Compare">
        <Pick which="a" label="A" />{B && <Pick which="b" label="B" />}
        <Select label="Weight matrix" value={key} options={keys.map((k) => ({ value: k, label: `${k}, ${A.state.params[k].shape.join(' × ')}` }))} onChange={setPick} />
        {B && same && <Check label="Match B's hidden units to A first" checked={match} onChange={setMatch} />}
        {B && !same && <p className="small muted">A and B have different designs, so their matrices cannot be subtracted.</p>}
      </Group>}
    >
      <Panel w={pb ? 4 : 6} title={`A: ${A.name}`} note="Rows are inputs and columns are units.">{heat(pa.data, `${key} in A`)}<div style={{ marginTop: 6 }}><ScaleKey lo={fmt(-max)} hi={fmt(max)} /></div></Panel>
      {pb && <Panel w={4} title={`B: ${B!.name}`} note={al ? 'Units reordered to match A.' : 'In its own unit order.'}>{heat(pb.data, `${key} in B`)}</Panel>}
      {diff && <Panel w={4} title="B minus A" note={`Size ${fmt(norm(diff))}, against ${fmt(norm(pa.data))} for A itself.${match ? '' : ' Match the units to see how much of it is only ordering.'}`}>{heat(diff, `${key} difference`)}</Panel>}
      <Panel w={6} title="Distribution of the weights">
        <Histogram lo={-max} hi={max} counts={hist(pa.data, max)} label={`${key} in A, standard deviation ${fmt(norm(pa.data) / Math.sqrt(pa.data.length))}`} color={c.cat[0]} />
        {pb && <div style={{ marginTop: 10 }}><Histogram lo={-max} hi={max} counts={hist(pb.data, max)} label={`${key} in B, standard deviation ${fmt(norm(pb.data) / Math.sqrt(pb.data.length))}`} color={c.cat[1]} /></div>}
      </Panel>
      <Panel w={6} title={`Singular values of ${key}`} note="How strongly the matrix acts along each of its own directions. Reordering units does not change them.">
        <LineChart height={220} xLabel="Position" yLabel="Singular value" title={`A, effective rank ${fmt(cur.effectiveRank)}`} series={[{ name: 'A', x: Array.from(cur.S, (_, i) => i + 1), y: cur.S, color: c.cat[0], points: cur.S.length < 24 }, ...(curB ? [{ name: 'B', x: Array.from(curB.S, (_, i) => i + 1), y: curB.S, color: c.cat[1], points: curB.S.length < 24 }] : [])]} />
      </Panel>
      <Panel w={7} title="Effective rank of every matrix">
        <div className="scroll-x"><table className="data">
          <thead><tr><th>Matrix</th><th>Shape</th><th className="n">Full rank</th><th className="n">Effective, A</th>{sb.length > 0 && <th className="n">Effective, B</th>}<th className="n">Stable, A</th><th className="n">Largest, A</th></tr></thead>
          <tbody>{sa.map((s) => <tr key={s.key} aria-selected={s.key === key}><td>{s.key}</td><td style={{ whiteSpace: 'nowrap' }}>{s.shape.join(' × ')}</td><td className="n">{s.S.length}</td><td className="n">{fmt(s.effectiveRank)}</td>{sb.length > 0 && <td className="n">{fmt(sb.find((q) => q.key === s.key)?.effectiveRank)}</td>}<td className="n">{fmt(s.stableRank)}</td><td className="n">{fmt(s.S[0])}</td></tr>)}</tbody>
        </table></div>
      </Panel>
      <Panel w={5} title="Counting directions">
        <Tex block>{`p_k = \\frac{\\sigma_k^2}{\\sum_j \\sigma_j^2}, \\quad \\text{effective} = e^{-\\sum_k p_k \\log p_k}`}</Tex>
        <Tex block>{`\\text{stable} = \\sum_k \\sigma_k^2 / \\sigma_1^2`}</Tex>
        <p className="small muted">Both equal the full rank when every direction is equally strong, and fall towards 1 when one direction dominates.</p>
      </Panel>
      {al && <Panel><Note>Matching moved B from distance {fmt(al.distBefore)} to {fmt(al.distAfter)} from A, over all weights.</Note></Panel>}
    </Lab>
  );
}
