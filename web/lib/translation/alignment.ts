export type Alignment = { source: string[]; target: string[]; weights: number[][] };

type Word = { text: string; indices: number[] };

function words(pieces: (string | null)[]) {
  const result: Word[] = [];
  let word: Word | undefined;
  pieces.forEach((piece, index) => {
    if (piece === null) return;
    if (piece.startsWith("▁") || !word) {
      word = { text: "", indices: [] };
      result.push(word);
    }
    word.text += piece.replaceAll("▁", "");
    word.indices.push(index);
  });
  return result.filter((w) => w.text.length > 0);
}

export function alignment(en: (string | null)[], hi: (string | null)[], weights: number[][]): Alignment {
  const source = words(en);
  const target = words(hi);
  return {
    source: source.map((w) => w.text),
    target: target.map((w) => w.text),
    weights: target.map((y) =>
      source.map((x) =>
        y.indices.reduce(
          (sum, row) => sum + x.indices.reduce((v, col) => v + (weights[row]?.[col] ?? 0), 0),
          0,
        ) / y.indices.length,
      ),
    ),
  };
}
