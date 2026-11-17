import d from "./data.json";

export type row = {
  k: string;
  label: string;
  params_m: number;
  mb: number;
  ms: number;
  em: number;
  f1: number;
  has_f1: number;
  no_acc: number;
  f1_ci: number[];
  main_f1: number;
  ood: Record<string, number>;
  ood_f1: number;
  ece_raw: number;
  ece_cal: number;
};

export type docrow = { k: string; label: string; oracle: number; all: number | null; bm25: number; dense: number; hybrid: number };

export const data = d as unknown as {
  rows: row[];
  doc: { rows: docrow[]; k: number; method: string; reader: string };
  recall: { ks: number[]; bm25: number[]; dense: number[]; hybrid: number[] };
};
