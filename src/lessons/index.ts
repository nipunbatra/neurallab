import { create } from 'zustand';
import { persist } from 'zustand/middleware';
import { BEYOND } from './beyond';
import { FOUNDATIONS } from './foundations';

export const LESSONS = [...FOUNDATIONS, ...BEYOND];

interface Progress {
  /** The option chosen before seeing the result, by lesson. */
  guesses: Record<string, number>;
  done: string[];
  guess(id: string, option: number): void;
  finish(id: string): void;
  clear(): void;
}
export const useProgress = create<Progress>()(persist((set) => ({
  guesses: {}, done: [],
  guess: (id, option) => set((s) => ({ guesses: { ...s.guesses, [id]: option } })),
  finish: (id) => set((s) => (s.done.includes(id) ? s : { done: [...s.done, id] })),
  clear: () => set({ guesses: {}, done: [] }),
}), { name: 'neurallab-lessons' }));
