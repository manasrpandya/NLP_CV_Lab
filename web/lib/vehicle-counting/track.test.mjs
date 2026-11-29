import assert from "node:assert/strict";
import { test } from "node:test";
import { Counter, Tracker } from "./track.mjs";

const detection = (x, y, score = 0.9, cls = 0) => ({
  box: [x - 0.07, y - 0.12, x + 0.07, y], cls, score,
});

test("tracks a low-confidence crossing and counts the first event once", () => {
  const tr = new Tracker();
  const counter = new Counter([[0.2, 0.5], [0.8, 0.5]]);
  assert.deepEqual(tr.update([detection(0.5, 0.45, 0.15)], 0), []);
  assert.deepEqual(counter.update(tr.update([detection(0.5, 0.47)], 0.16), 0.16), []);
  const rows = tr.update([detection(0.5, 0.52, 0.15, 3)], 0.32);
  assert.equal(rows[0].id, 1);
  assert.deepEqual(counter.update(rows, 0.32), [{ id: 1, cls: 0, direction: 1, t: 0.32 }]);
  assert.deepEqual(counter.update([{ ...rows[0], box: detection(0.5, 0.45).box }], 0.48), []);
  assert.equal(tr.update([detection(0.5, 0.48)], 1.2)[0].id, 2);
});

test("direction is signed and the line ends at its endpoints", () => {
  const c = new Counter([[0.2, 0.5], [0.8, 0.5]]);
  for (const [id, x, cls] of [[1, 0.6, 2], [2, 0.9, 1]]) {
    assert.deepEqual(c.update([{ id, cls, box: detection(x, 0.55).box, hits: 1 }], 0), []);
  }
  const crossed = c.update([
    { id: 1, cls: 2, box: detection(0.6, 0.45).box, hits: 2 },
    { id: 2, cls: 1, box: detection(0.9, 0.45).box, hits: 2 },
  ], 0.16);
  assert.deepEqual(crossed, [{ id: 1, cls: 2, direction: 0, t: 0.16 }]);
});
