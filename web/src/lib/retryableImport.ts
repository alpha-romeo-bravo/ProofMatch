/**
 * A dynamic import that is fetched once it is asked for and kept once it has
 * arrived. A failed fetch is not kept: the next ask tries again, so a lost
 * connection never leaves the module unreachable.
 */
export function retryableImport<T>(load: () => Promise<{ default: T }>) {
  let loaded: T | null = null;
  let loading: Promise<T> | null = null;

  return {
    /** The module, if it has already arrived. */
    peek(): T | null {
      return loaded;
    },
    load(): Promise<T> {
      if (loaded !== null) return Promise.resolve(loaded);
      loading ??= load().then(
        (module) => {
          loaded = module.default;
          loading = null;
          return module.default;
        },
        (reason: unknown) => {
          loading = null;
          throw reason;
        },
      );
      return loading;
    },
  };
}
