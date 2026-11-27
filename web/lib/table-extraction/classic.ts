import { type Region, suppress } from "./geometry";

function lines(ink: Uint8Array, w: number, h: number, across: boolean, length: number) {
  const found = new Uint8Array(w * h);
  const extent = across ? w : h;
  const count = across ? h : w;
  const step = across ? 1 : w;
  for (let i = 0; i < count; i++) {
    const base = i * (across ? w : 1);
    let start = 0;
    for (let j = 0; j <= extent; j++) {
      if (j < extent && ink[base + j * step]) continue;
      if (j - start >= length) {
        for (let k = start; k < j; k++) found[base + k * step] = 1;
      }
      start = j + 1;
    }
  }
  return found;
}

export function detectLines(im: ImageBitmap) {
  const scale = Math.min(1, 1000 / Math.max(im.width, im.height));
  const w = Math.max(1, Math.round(im.width * scale));
  const h = Math.max(1, Math.round(im.height * scale));
  const ctx = new OffscreenCanvas(w, h).getContext("2d", { willReadFrequently: true })!;
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(im, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const ink = new Uint8Array(w * h);
  for (let p = 0; p < ink.length; p++) {
    ink[p] = Number(0.299 * rgba[4 * p] + 0.587 * rgba[4 * p + 1] + 0.114 * rgba[4 * p + 2] <= 185);
  }
  const across = lines(ink, w, h, true, Math.max(3, Math.floor(w / 18)) | 1);
  const down = lines(ink, w, h, false, Math.max(3, Math.floor(h / 26)) | 1);
  const mask = new Uint8Array(w * h);
  for (let p = 0; p < mask.length; p++) {
    if (!(across[p] || down[p])) continue;
    const x = p % w;
    const y = Math.floor(p / w);
    for (let j = Math.max(0, y - 1); j <= Math.min(h - 1, y + 1); j++) {
      for (let i = Math.max(0, x - 1); i <= Math.min(w - 1, x + 1); i++) mask[j * w + i] = 1;
    }
  }
  const queue = new Int32Array(w * h);
  const found: Region[] = [];
  for (let s = 0; s < mask.length; s++) {
    if (!mask[s]) continue;
    let tail = 1;
    queue[0] = s;
    mask[s] = 0;
    let x0 = w, y0 = h, x1 = 0, y1 = 0, horizontal = 0, vertical = 0, crossings = 0;
    for (let head = 0; head < tail; head++) {
      const p = queue[head];
      const x = p % w;
      const y = Math.floor(p / w);
      x0 = Math.min(x0, x);
      x1 = Math.max(x1, x + 1);
      y0 = Math.min(y0, y);
      y1 = Math.max(y1, y + 1);
      horizontal += across[p];
      vertical += down[p];
      crossings += across[p] & down[p];
      for (let j = Math.max(0, y - 1); j <= Math.min(h - 1, y + 1); j++) {
        for (let i = Math.max(0, x - 1); i <= Math.min(w - 1, x + 1); i++) {
          const q = j * w + i;
          if (mask[q]) {
            queue[tail++] = q;
            mask[q] = 0;
          }
        }
      }
    }
    const bw = x1 - x0;
    const bh = y1 - y0;
    if (bw < 0.12 * w || bh < 0.022 * h || horizontal < 1.7 * bw || vertical < 1.7 * bh) continue;
    found.push({
      box: [x0 * im.width / w, y0 * im.height / h, x1 * im.width / w, y1 * im.height / h],
      label: "table", score: 0.6 + 0.4 * Math.min(1, crossings / 36),
    });
  }
  return suppress(found, 0.45);
}
