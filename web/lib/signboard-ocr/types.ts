export type Lang = "en" | "hi";
export type Point = [number, number];
export type Quad = [Point, Point, Point, Point];
export type Word = { quad: Quad; text: string };
export type Line = Word & { translated: string };
export type Backend = "webgpu" | "wasm";
export type Prepared = { width: number; height: number; words: Word[]; lines: Word[]; backend: Backend };
export type Request = { id: number; blob: Blob; lang: Lang; forceWasm: boolean };
export type TranslateRequest = Omit<Request, "blob"> & { lines: string[] };
export type WorkerEvent<T> =
  | { id: number; kind: "progress"; message: string }
  | { id: number; kind: "error"; message: string }
  | { id: number; kind: "result"; result: T };

export async function preferredBackend(force: boolean): Promise<Backend> {
  if (!force) {
    try {
      const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
      if (await gpu?.requestAdapter()) return "webgpu";
    } catch {
      // use the cpu if the browser prevents adapter access
    }
  }
  return "wasm";
}

export async function gpuDeadline<T>(job: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([
      job,
      new Promise<never>((_, reject) => {
        timer = setTimeout(() => reject(new Error("graphics backend timed out")), 20000);
      }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}
