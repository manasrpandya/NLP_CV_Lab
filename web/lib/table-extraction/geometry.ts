export type Box = [number, number, number, number];
export type Region = { box: Box; label: string; score: number };
export type Cell = { row: number; col: number; rows: number; cols: number; box: Box; text: string };
export type Table = { region: Region; crop: Box; rotated: boolean; cells: Cell[] };
export type Mode = "transformer" | "lines";

const area = ([x1, y1, x2, y2]: Box) => Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
const intersect = (a: Box, b: Box): Box => [
  Math.max(a[0], b[0]), Math.max(a[1], b[1]), Math.min(a[2], b[2]), Math.min(a[3], b[3]),
];

export function suppress(regions: Region[], cutoff: number) {
  const kept: Region[] = [];
  for (const region of [...regions].sort((a, b) => b.score - a.score)) {
    if (area(region.box) && kept.every(({ box }) => {
      const overlap = area(intersect(region.box, box));
      return overlap <= cutoff * (area(region.box) + area(box) - overlap);
    })) kept.push(region);
  }
  return kept;
}

export function makeGrid(regions: Region[]) {
  const rows = suppress(regions.filter(r => r.label === "table row"), 0.45)
    .sort((a, b) => (a.box[1] + a.box[3]) - (b.box[1] + b.box[3]));
  const cols = suppress(regions.filter(r => r.label === "table column"), 0.45)
    .sort((a, b) => (a.box[0] + a.box[2]) - (b.box[0] + b.box[2]));
  const axis = rows.flatMap((r, row) => cols.map((c, col): Cell => ({
    row, col, rows: 1, cols: 1, box: intersect(r.box, c.box), text: "",
  })));
  const spans = regions.filter(r => ["table spanning cell", "table projected row header"].includes(r.label))
    .sort((a, b) => b.score - a.score);
  const used = new Set<Cell>();
  const cells: Cell[] = [];
  for (const span of spans) {
    const hits = axis.filter(c => area(c.box) && area(intersect(c.box, span.box)) >= 0.5 * area(c.box));
    if (hits.length < 2 || hits.some(c => used.has(c))) continue;
    const row = Math.min(...hits.map(c => c.row));
    const col = Math.min(...hits.map(c => c.col));
    const nr = Math.max(...hits.map(c => c.row)) - row + 1;
    const nc = Math.max(...hits.map(c => c.col)) - col + 1;
    if (hits.length !== nr * nc) continue;
    for (const c of hits) used.add(c);
    cells.push({ row, col, rows: nr, cols: nc, text: "", box: [
      Math.min(...hits.map(c => c.box[0])), Math.min(...hits.map(c => c.box[1])),
      Math.max(...hits.map(c => c.box[2])), Math.max(...hits.map(c => c.box[3])),
    ] });
  }
  return [...cells, ...axis.filter(c => !used.has(c))].sort((a, b) => a.row - b.row || a.col - b.col);
}

export function uprightCrop(source: CanvasImageSource, crop: Box, rotated: boolean) {
  const [x, y, x2, y2] = crop;
  const w = x2 - x;
  const h = y2 - y;
  const canvas = new OffscreenCanvas(rotated ? h : w, rotated ? w : h);
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  if (rotated) {
    ctx.translate(h, 0);
    ctx.rotate(Math.PI / 2);
  }
  ctx.drawImage(source, x, y, w, h, 0, 0, w, h);
  return canvas;
}

export function pageBox(table: Table, [x1, y1, x2, y2]: Box): Box {
  const [x, y, , bottom] = table.crop;
  return table.rotated
    ? [x + y1, bottom - x2, x + y2, bottom - x1]
    : [x + x1, y + y1, x + x2, y + y2];
}

export function rowCount(cells: Cell[]) {
  return cells.reduce((n, cell) => Math.max(n, cell.row + cell.rows), 0);
}

export function csv(cells: Cell[]) {
  const width = cells.reduce((n, cell) => Math.max(n, cell.col + cell.cols), 0);
  const rows = Array.from({ length: rowCount(cells) }, () => Array<string>(width).fill(""));
  for (const cell of cells) rows[cell.row][cell.col] = cell.text;
  return rows.map(row => row.map(value => {
    const text = /^\s*[=+\-@\t\r]/.test(value) && !/^-?\d+(\.\d+)?$/.test(value.trim()) ? "'" + value : value;
    return '"' + text.replaceAll('"', '""') + '"';
  }).join(",")).join("\r\n");
}
