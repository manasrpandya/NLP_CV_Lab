export type Mode = "safe" | "creative";
export type Word = { text: string; heat: number[] };
export type Request = { id: number; image: string; mode: Mode; wasm: boolean };
export type Reply =
  | { id: number; type: "loading"; pct?: number; mb?: number }
  | { id: number; type: "encoding" }
  | { id: number; type: "word"; word: Word }
  | { id: number; type: "done"; alternatives: Word[][]; backend: "wasm" | "webgpu" }
  | { id: number; type: "error"; message: string };
