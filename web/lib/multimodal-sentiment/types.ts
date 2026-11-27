export const labels = ["negative", "neutral", "positive"] as const;
export const methods = ["caption only", "photo only", "combined"] as const;
export type Method = (typeof methods)[number];

export type Request = { id: number; caption: string; image: File | string; forceWasm: boolean };
export type Prediction = {
  scores: Record<Method, number[]>;
  textWeight: number;
  backend: "webgpu" | "wasm";
};
export type Reply =
  | { id: number; type: "progress"; message: string; loaded?: number; total?: number }
  | { id: number; type: "out"; prediction: Prediction }
  | { id: number; type: "error"; message: string };
