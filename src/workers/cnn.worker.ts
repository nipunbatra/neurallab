/// <reference lib="webworker" />
import { loadDigits } from '../data/digits';
import type { CnnConfig } from '../cnn/config';
import { CnnTask } from '../cnn/task';
import { chooseBackend } from '../nn/tf/backend';
import { serve } from './loop';

serve<CnnConfig>(async (cfg, busy) => {
  busy('Checking what this device can compute with');
  const { active, tried } = await chooseBackend(cfg.engine);
  busy('Loading the digit images');
  const digits = await loadDigits(cfg.base);
  busy('Setting up both networks');
  return new CnnTask(cfg, digits, active, tried).init();
});
