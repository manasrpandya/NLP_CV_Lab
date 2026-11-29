export type Mode = "fast" | "detailed";
export type Backend = "webgpu" | "wasm";
export type Candidate = { answer: string; score: number };
export type Ask = {
  id: number;
  image: string;
  question: string;
  mode: Mode;
  wasm: boolean;
  explain?: boolean;
};
export type Reply =
  | { id: number; kind: "progress"; text: string }
  | { id: number; kind: "answer"; answer: string; choices: Candidate[]; backend: Backend; ms: number }
  | { id: number; kind: "heat"; cells: number[] }
  | { id: number; kind: "done" }
  | { id: number; kind: "error"; message: string };

export const side = 3;
