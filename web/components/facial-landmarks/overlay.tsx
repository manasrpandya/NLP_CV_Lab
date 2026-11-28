"use client";

import { useEffect, useRef } from "react";

import { eyeInfo, square, type Box, type Face, type Point } from "@/lib/facial-landmarks/geometry";

const jaw = Array.from({ length: 33 }, (_, i) => i);
const chains = [jaw, [33, 34, 35, 36, 37, 38, 39, 40, 41, 33],
  [42, 43, 44, 45, 46, 47, 48, 49, 50, 42], [51, 52, 53, 54],
  [55, 56, 57, 58, 59], [76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 76],
  [88, 89, 90, 91, 92, 93, 94, 95, 88]];
const aqua = "#62f0d0";
const amber = "#ffc66e";
const white = "#f9fafb";
const ink = "#15211e";

function path(ctx: CanvasRenderingContext2D, xy: Point[], color: string, width: number, closed = false) {
  ctx.beginPath();
  ctx.moveTo(...xy[0]);
  for (const p of xy.slice(1)) ctx.lineTo(...p);
  if (closed) ctx.closePath();
  ctx.strokeStyle = ink;
  ctx.lineWidth = width * 2.4;
  ctx.stroke();
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}

function rect(ctx: CanvasRenderingContext2D, [x, y, r, b]: Box, color: string, width: number) {
  path(ctx, [[x, y], [r, y], [r, b], [x, b]], color, width, true);
}

function dot(ctx: CanvasRenderingContext2D, p: Point, color: string, r: number) {
  ctx.beginPath();
  ctx.arc(p[0], p[1], r + 0.5, 0, Math.PI * 2);
  ctx.fillStyle = ink;
  ctx.fill();
  ctx.beginPath();
  ctx.arc(p[0], p[1], r, 0, Math.PI * 2);
  ctx.fillStyle = color;
  ctx.fill();
}

function drawFace(ctx: CanvasRenderingContext2D, face: Face, threshold: number, style: number) {
  if (face.points) {
    const pts = face.points;
    for (const chain of chains) path(ctx, chain.map((k) => pts[k]), white, 0.75 * style);
    pts.slice(0, 96).forEach((p, i) => {
      if (i < 60 || i >= 76) dot(ctx, p, white, style * 0.85);
    });
    for (const e of eyeInfo(pts, threshold)) {
      const color = e.open ? aqua : amber;
      path(ctx, e.contour, color, 1.25 * style, true);
      if (e.open) dot(ctx, e.pupil, color, style * 1.5);
    }
  } else {
    face.eyes?.forEach((box) => rect(ctx, box, aqua, 1.7 * style));
  }
}

type Props = {
  width: number; height: number; faces: Face[]; active: number;
  threshold: number; onSelect: (n: number) => void;
};

export function Overlay({ width, height, faces, active, threshold, onSelect }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const factor = Math.min(1, 1600 / Math.max(width, height));
  const w = Math.round(width * factor);
  const h = Math.round(height * factor);
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(w / width, 0, 0, h / height, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.lineJoin = "round";
    const style = Math.max(width, height) / 650;
    faces.forEach((face, idx) => {
      const [x, y] = face.box;
      const color = idx === active ? aqua : white;
      rect(ctx, face.box, color, (idx === active ? 1.8 : 1.1) * style);
      ctx.font = `bold ${12 * style}px monospace`;
      const label = String(idx + 1);
      ctx.fillStyle = color;
      ctx.fillRect(x, y, ctx.measureText(label).width + 9 * style, 17 * style);
      ctx.fillStyle = ink;
      ctx.fillText(label, x + 4 * style, y + 12 * style);
      drawFace(ctx, face, threshold, style);
    });
  }, [width, height, w, h, faces, active, threshold]);

  return (
    <canvas
      ref={ref} width={w} height={h} aria-hidden="true"
      className="absolute inset-0 h-full w-full"
      onClick={(e) => {
        const r = e.currentTarget.getBoundingClientRect();
        const x = (e.clientX - r.left) * width / r.width;
        const y = (e.clientY - r.top) * height / r.height;
        const i = faces.findIndex(({ box: [l, t, r, b] }) => x >= l && x <= r && y >= t && y <= b);
        if (i >= 0) onSelect(i);
      }}
    />
  );
}

export function Detail({ im, face, active, threshold }: { im: HTMLImageElement; face: Face; active: number; threshold: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const ctx = ref.current?.getContext("2d");
    if (!ctx) return;
    const frame = square(face.box, 1.22);
    const scale = 380 / frame.side;
    ctx.setTransform(scale, 0, 0, scale, -frame.x * scale, -frame.y * scale);
    ctx.fillStyle = ink;
    ctx.fillRect(frame.x, frame.y, frame.side, frame.side);
    ctx.drawImage(im, 0, 0);
    ctx.lineJoin = "round";
    drawFace(ctx, face, threshold, 1.3 / scale);
  }, [im, face, threshold]);
  return <canvas ref={ref} width={380} height={380} role="img" aria-label={`zoomed view of face ${active + 1}`} className="aspect-square w-full bg-line" />;
}
