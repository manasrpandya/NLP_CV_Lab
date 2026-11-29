export type Mode = "zero" | "probe" | "mobile";
export type Item = { id: number; file: string; title: string; type: string };
export type Catalog = { catalogue: Item[]; samples: Item[] };
export type Field = { name: string; value: string; confidence: number };

export type Request = { id: number; image: string | Blob; imageKey: number; mode: Mode; forceWasm: boolean };
export type Result = { fields: Field[]; title: string; matches: number[]; backend: "webgpu" | "wasm" };
export type Reply =
  | { id: number; kind: "progress"; message: string; percent?: number }
  | { id: number; kind: "result"; result: Result }
  | { id: number; kind: "error"; message: string };

export const assets = "/product-recognition";
