export type Point = [number, number];
export type Box = [number, number, number, number];
export type Mode = "landmarks" | "haar";
export type Face = { box: Box; points?: Point[]; eyes?: Box[] };
export type Frame = { x: number; y: number; side: number };

export const eyeRings = [[60, 61, 62, 63, 64, 65, 66, 67], [68, 69, 70, 71, 72, 73, 74, 75]];

export function square([x1, y1, x2, y2]: Box, scale = 1.25): Frame {
  const side = scale * Math.max(x2 - x1, y2 - y1);
  return { x: (x1 + x2 - side) / 2, y: (y1 + y2 - side) / 2, side };
}

export function iou(a: Box, b: Box) {
  const area = ([x1, y1, x2, y2]: Box) => (x2 - x1) * (y2 - y1);
  const inter = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]))
    * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return inter / (area(a) + area(b) - inter);
}

export function decode(a: Float32Array, frame: Frame): Point[] {
  const n = 32;
  return Array.from({ length: 98 }, (_, i) => {
    const start = i * n * n;
    let k = start;
    for (let j = start + 1; j < start + n * n; j++) if (a[j] > a[k]) k = j;
    const x = (k - start) % n;
    const y = Math.floor((k - start) / n);
    const sub = (v: number, stride: number) => {
      if (v === 0 || v === n - 1) return 0;
      const lo = a[k - stride];
      const hi = a[k + stride];
      return Math.max(-0.5, Math.min(0.5, 0.5 * (hi - lo) / Math.max(2 * a[k] - lo - hi, 1e-6)));
    };
    return [
      frame.x + ((x + 0.5 + sub(x, 1)) / n) * frame.side,
      frame.y + ((y + 0.5 + sub(y, n)) / n) * frame.side,
    ];
  });
}

const dist = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);

export function eyeInfo(points: Point[], threshold: number) {
  return eyeRings.map((ring, i) => {
    const p = ring.map((k) => points[k]);
    const width = Math.max(dist(p[0], p[4]), 1e-7);
    const ratio = (dist(p[1], p[7]) + dist(p[2], p[6]) + dist(p[3], p[5])) / (3 * width);
    const pupil = points[96 + i];
    const fraction = ((pupil[0] - p[0][0]) * (p[4][0] - p[0][0])
      + (pupil[1] - p[0][1]) * (p[4][1] - p[0][1])) / (width * width);
    return { contour: p, pupil, open: ratio >= threshold, fraction };
  });
}

export function gaze(eyes: ReturnType<typeof eyeInfo>) {
  const open = eyes.filter((e) => e.open);
  if (!open.length) return "unavailable";
  const avg = open.reduce((a, b) => a + b.fraction, 0) / open.length;
  return avg < 0.42 ? "toward image left" : avg > 0.58 ? "toward image right" : "near centre";
}
