import type { Edit, Span } from "./edits";

export type Method = "gated" | "all";
export type Backend = "webgpu" | "wasm";
export type Job = {
  id: number;
  action: "detect" | "correct";
  method: Method;
  text: string;
  forceWasm: boolean;
};
type Base = Pick<Job, "id" | "action">;
export type Reply = Base & (
  | { kind: "status"; text: string }
  | { kind: "download"; model: string; pct: number; total: number }
  | { kind: "detected"; marks: Span[]; skipped: number; backend: Backend }
  | { kind: "corrected"; edits: Edit[]; skipped: number; sent: number; backend: Backend }
  | { kind: "error"; text: string }
);

export const models = {
  detector: "manasrpandya/gec-detector-onnx",
  corrector: "manasrpandya/gec-corrector-onnx",
};
export const inputLimit = 1200;
