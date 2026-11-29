export const labels = [
  "cartwheel",
  "clap",
  "dive",
  "golf swing",
  "pull-up",
  "push-up",
  "ride a bike",
  "shoot a basketball",
] as const;

export const methods = [
  { id: "mean", title: "average", sub: "blend the frames together",
    description: "looks at every frame and puts equal weight on each one." },
  { id: "gru", title: "sequence", sub: "read frames in order",
    description: "looks at one frame at a time and carries what it saw forward to the next." },
  { id: "transformer", title: "attention", sub: "compare frames across time",
    description: "looks at how frames relate to one another, even when they are far apart." },
] as const;

export const frameCount = 8;
export const clipLimit = 30;
export const uploadLimit = 100;
export type Method = (typeof methods)[number]["id"];
export type Backend = "webgpu" | "wasm";

export type Request =
  | { id: number; kind: "invalidate"; clip: number }
  | { id: number; kind: "run"; clip: number; images: Blob[]; method: Method; forceWasm: boolean };

export type Prediction = {
  scores: number[];
  timeline: number[][];
  impact: number[];
  backend: Backend;
};

export type Reply =
  | { id: number; kind: "progress"; text: string; pct?: number }
  | { id: number; kind: "error"; text: string }
  | { id: number; kind: "result"; prediction: Prediction };

export function winner(scores: number[]) {
  return scores.indexOf(Math.max(...scores));
}

export function percent(v: number) {
  return `${(100 * v).toFixed(1)}%`;
}
