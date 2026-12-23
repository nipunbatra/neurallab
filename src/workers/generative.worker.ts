/// <reference lib="webworker" />
import { GenTask, defaultView, type GenRun, type GenView } from '../gen/task';
import { serve } from './loop';

// The view outlives a rebuild, so changing a hyperparameter keeps the time slider where it was.
let view: GenView = defaultView;

serve<GenRun>((run) => {
  const task = new GenTask(run, view);
  const call = task.call.bind(task);
  task.call = (name, args) => {
    if (name === 'view') view = args[0] as GenView;
    return call(name, args);
  };
  return task;
});
