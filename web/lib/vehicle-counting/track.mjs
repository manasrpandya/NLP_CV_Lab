export const classes = ["car", "bus", "truck", "van"];

/** @typedef {[number, number]} Point */
/** @typedef {[number, number, number, number]} Box */
/** @typedef {[Point, Point]} Line */
/** @typedef {{ box: Box, cls: number, score: number }} Detection */
/** @typedef {{ box: Box, cls: number, id: number, hits: number }} Observation */
/** @typedef {{ id: number, cls: number, direction: number, t: number }} Crossing */
/** @typedef {{ box: Box, id: number, t: number, votes: number[], velocity: number[], hits: number }} Track */

/** @param {Box} a @param {Box} b */
function iou(a, b) {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h;
  return union > 0 ? w * h / union : 0;
}

/** @param {Track} tr */
function cls(tr) {
  return tr.votes.indexOf(Math.max(...tr.votes));
}

/** @param {Track} tr @param {Detection} d @param {number} t */
function update(tr, d, t) {
  const dt = t - tr.t;
  if (dt > 0) tr.velocity = tr.velocity.map((v, i) => 0.35 * v + 0.65 * (d.box[i] - tr.box[i]) / dt);
  tr.box = d.box;
  tr.t = t;
  tr.hits++;
  tr.votes[d.cls] += d.score;
}

export class Tracker {
  /** @type {Map<number, Track>} */
  tracks = new Map();
  next = 1;

  /** @param {Detection[]} detections @param {number} t @returns {Observation[]} */
  update(detections, t) {
    for (const [k, tr] of this.tracks) {
      if (t - tr.t > 0.8) this.tracks.delete(k);
    }
    const free = new Set(this.tracks.keys());
    const matched = [];
    const high = detections.filter(d => d.score >= 0.30);
    const low = detections.filter(d => d.score >= 0.12 && d.score < 0.30);
    for (const pass of [{ pool: high, gate: 0.18 }, { pool: low, gate: 0.28 }]) {
      const { pool, gate } = pass;
      const pairs = [];
      for (const k of free) {
        const tr = this.tracks.get(k);
        if (!tr) continue;
        const dt = Math.min(t - tr.t, 0.4);
        /** @type {Box} */
        const predicted = [0, 0, 0, 0];
        for (let i = 0; i < 4; i++) predicted[i] = tr.box[i] + dt * tr.velocity[i];
        pool.forEach((d, j) => {
          const overlap = Math.max(iou(predicted, d.box), 0.85 * iou(tr.box, d.box));
          if (overlap >= gate) pairs.push({ k, j, cost: 1 - overlap + 0.06 * Number(cls(tr) !== d.cls) });
        });
      }
      pairs.sort((a, b) => a.cost - b.cost || a.k - b.k || a.j - b.j);
      const taken = new Set();
      for (const { k, j } of pairs) {
        const tr = this.tracks.get(k);
        if (tr && free.has(k) && !taken.has(j)) {
          update(tr, pool[j], t);
          free.delete(k);
          taken.add(j);
          matched.push(tr);
        }
      }
      if (pool === high) {
        pool.forEach((d, j) => {
          if (taken.has(j)) return;
          /** @type {Track} */
          const tr = {
            id: this.next++, box: d.box, t, hits: 0,
            votes: [0, 0, 0, 0], velocity: [0, 0, 0, 0],
          };
          update(tr, d, t);
          this.tracks.set(tr.id, tr);
          matched.push(tr);
        });
      }
    }
    return matched.map(tr => ({ box: tr.box, cls: cls(tr), id: tr.id, hits: tr.hits }));
  }
}

export class Counter {
  /** @type {Map<number, [number, number, number]>} */
  previous = new Map();
  /** @type {Set<number>} */
  counted = new Set();

  /** @param {Line} line */
  constructor([a, b]) {
    this.a = a;
    this.dx = b[0] - a[0];
    this.dy = b[1] - a[1];
    this.length = Math.hypot(this.dx, this.dy);
    if (!this.length) throw new Error("the line needs two distinct points");
  }

  /** @param {Observation[]} tracks @param {number} t @returns {Crossing[]} */
  update(tracks, t) {
    const events = [];
    for (const { id, cls, box, hits } of tracks) {
      if (this.counted.has(id)) continue;
      const x = (box[0] + box[2]) / 2;
      const y = box[3];
      const distance = (this.dx * (y - this.a[1]) - this.dy * (x - this.a[0])) / this.length;
      if (Math.abs(distance) < 0.008) continue;
      const prior = this.previous.get(id);
      this.previous.set(id, [x, y, distance]);
      if (!prior || prior[2] * distance >= 0 || hits < 2) continue;
      const [px, py, pd] = prior;
      const frac = pd / (pd - distance);
      const ix = px + frac * (x - px);
      const iy = py + frac * (y - py);
      const along = ((ix - this.a[0]) * this.dx + (iy - this.a[1]) * this.dy) / this.length ** 2;
      if (along >= 0 && along <= 1) {
        this.counted.add(id);
        this.previous.delete(id);
        events.push({ id, cls, direction: Number(distance > 0), t });
      }
    }
    return events;
  }
}
