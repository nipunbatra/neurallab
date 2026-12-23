/** Job kinds beyond a plain training session, keyed by name. */
export interface JobMap {
  /** Placeholder replaced below; keeps the mapped type non-empty. */
  echo: { input: { value: number }; output: number };
}

export const JOBS: { [K in keyof JobMap]: (input: JobMap[K]['input'], tick?: (done: number) => void) => JobMap[K]['output'] } = {
  echo: (i) => i.value,
};
