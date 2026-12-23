import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource-variable/atkinson-hyperlegible-next';
import './ui/styles.css';
import { App } from './App';
import { applyPrefs, usePrefs } from './ui/theme';

applyPrefs(usePrefs.getState());
createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>);
