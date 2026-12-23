import { Component, Suspense, useEffect, useState, type ErrorInfo, type ReactNode } from 'react';
import { GROUPS, LABS } from './labs/registry';
import { useRoute } from './lib/router';
import { usePlayground } from './store/playground';
import { Button, Note, Segmented } from './ui/controls';
import { applyPrefs, usePrefs, type Mode } from './ui/theme';

class Boundary extends Component<{ children: ReactNode; path: string }, { error: Error | null; path: string }> {
  state = { error: null as Error | null, path: this.props.path };
  static getDerivedStateFromError(error: Error) { return { error }; }
  static getDerivedStateFromProps(p: { path: string }, s: { path: string }) { return p.path !== s.path ? { error: null, path: p.path } : null; }
  componentDidCatch(e: Error, i: ErrorInfo) { console.error(e, i.componentStack); }
  render() {
    if (!this.state.error) return this.props.children;
    return <div className="page"><Note kind="bad">This lab stopped with an error: {this.state.error.message}. Reload the page to start it again. Your saved experiments are not affected.</Note></div>;
  }
}

export function App() {
  const route = useRoute();
  const prefs = usePrefs();
  const [menu, setMenu] = useState(false);
  const engine = usePlayground((s) => s.engine);
  useEffect(() => applyPrefs(prefs), [prefs.mode, prefs.theme]);
  useEffect(() => { setMenu(false); scrollTo(0, 0); }, [route.path]);
  const base = route.path.split('/')[0];
  const lab = LABS.find((l) => l.path === base) ?? LABS[0];
  useEffect(() => { document.title = `${lab.title} · NeuralLab`; }, [lab]);
  const Page = lab.page;
  return (
    <div className="app">
      <button type="button" className="scrim" data-open={menu} aria-label="Close menu" tabIndex={-1} onClick={() => setMenu(false)} />
      <nav className="rail" data-open={menu} aria-label="Laboratories">
        <a className="brand" href="#/playground">
          <svg viewBox="0 0 32 32" width="26" height="26" aria-hidden="true"><path d="M3 8h26" stroke="#7fd4cb" strokeWidth="4" strokeLinecap="round" /><path d="M3 16c5-4 8 4 13 0s8 4 13 0" stroke="#e8a92e" strokeWidth="4" strokeLinecap="round" fill="none" /><path d="M3 24h26" stroke="#dcebea" strokeWidth="4" strokeLinecap="round" /></svg>
          NeuralLab
        </a>
        {GROUPS.map((g) => {
          const items = LABS.filter((l) => l.group === g);
          return items.length > 0 && (
            <div key={g}>
              <h2>{g}</h2>
              {items.map((l) => <a key={l.path} className="lab" href={`#/${l.path}`} aria-current={l === lab ? 'page' : undefined} onClick={() => setMenu(false)}>{l.title}</a>)}
            </div>
          );
        })}
      </nav>
      <main className="main">
        <div className="topbar">
          <Button className="menu-button" icon="menu" aria-label="Open the list of labs" onClick={() => setMenu(true)} />
          <Segmented<Mode> label="Level of detail" value={prefs.mode} onChange={prefs.setMode} options={[{ value: 'beginner', label: 'Beginner' }, { value: 'advanced', label: 'Advanced' }, { value: 'research', label: 'Research' }, { value: 'presentation', label: 'Present' }]} />
          <span className="spacer" />
          {base === 'playground' && engine && <span className="engine-chip hide-sm" title="The engine that is computing right now">{engine}</span>}
          <Button variant="quiet" icon={prefs.theme === 'dark' ? 'sun' : 'moon'} aria-label={prefs.theme === 'dark' ? 'Use the light theme' : 'Use the dark theme'} onClick={() => prefs.setTheme(prefs.theme === 'dark' ? 'light' : 'dark')} />
        </div>
        <Boundary path={base}>
          <Suspense fallback={<div className="page"><p className="muted">Loading the lab.</p></div>}><Page /></Suspense>
        </Boundary>
      </main>
    </div>
  );
}
