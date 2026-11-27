import type { Mode, Table } from "./geometry";

export type Request = { id: number; image: Blob; mode: Mode; wasm: boolean };
export type Reply =
  | { id: number; type: "status"; text: string }
  | { id: number; type: "error"; text: string }
  | { id: number; type: "result"; tables: Table[]; width: number; height: number };
