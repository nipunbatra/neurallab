import { useSyncExternalStore } from 'react';

/** Hash routes work on any static host without server rewrites: #/lab?key=value */
export interface Route {
  path: string;
  query: URLSearchParams;
}
let last = '';
let cached: Route = { path: '', query: new URLSearchParams() };
function read(): Route {
  const h = location.hash;
  if (h !== last || !cached.path) {
    last = h;
    const [path, q = ''] = h.replace(/^#\/?/, '').split('?');
    cached = { path: path || 'playground', query: new URLSearchParams(q) };
  }
  return cached;
}
const sub = (f: () => void) => {
  addEventListener('hashchange', f);
  return () => removeEventListener('hashchange', f);
};
export const useRoute = (): Route => useSyncExternalStore(sub, read);
export const go = (path: string, query = ''): void => {
  location.hash = `#/${path}${query ? `?${query}` : ''}`;
};
