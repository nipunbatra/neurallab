/// <reference lib="webworker" />
import { TransformerLab, type TransformerConfig } from '../seq/transformer-lab';
import { serve } from './loop';

serve<TransformerConfig>((cfg) => new TransformerLab(cfg));
