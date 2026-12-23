/// <reference lib="webworker" />
import { ArchTask, wantsAccelerator, type ArchConfig } from '../architecture/train';
import { loadDigits } from '../data/digits';
import { serve } from './loop';

serve<ArchConfig>(async (cfg, busy) => {
  let digits;
  let backend = null;
  if (cfg.task === 'digits') {
    busy('Loading the digit images');
    digits = await loadDigits(cfg.base);
  }
  if (wantsAccelerator(cfg)) {
    busy('Checking what this device can compute with');
    const { chooseBackend } = await import('../nn/tf/backend');
    backend = (await chooseBackend('auto')).active;
  }
  return new ArchTask(cfg, digits, backend).init();
});
