import assert from "node:assert/strict";
import test from "node:test";
import { buildDensity, createStudy, describeLook, pointOnImage } from "./heatmap.js";

test("looks off the image stay out of the map", () => {
  assert.equal(pointOnImage({ x: 5, y: 5 }, { left: 10, top: 10, width: 100, height: 80 }), null);
  const inside = pointOnImage({ x: 60, y: 50 }, { left: 10, top: 10, width: 100, height: 80 });
  assert.ok(Math.abs(inside.x - 0.5) < 0.001);
  assert.ok(Math.abs(inside.y - 0.5) < 0.001);
});

test("time on the image and away are kept apart", () => {
  const study = createStudy();
  const rect = { left: 0, top: 0, width: 100, height: 100 };
  study.start(0);
  study.sample({ x: 10, y: 10 }, rect, 100);
  study.sample({ x: 400, y: 10 }, rect, 180);
  const snapshot = study.snapshot();
  assert.equal(snapshot.onImageMs, 100);
  assert.equal(snapshot.awayMs, 80);
  assert.equal(snapshot.hits.length, 1);
  assert.equal(snapshot.hits[0].t, 100);
});

test("the summary names where the looking stayed", () => {
  const text = describeLook({
    hits: [{ x: 0.8, y: 0.1, w: 500, t: 200 }],
    onImageMs: 2000,
    awayMs: 1000,
  });
  assert.match(text, /upper right/);
  assert.match(text, /2 seconds/);
  const off = describeLook({ hits: [], onImageMs: 0, awayMs: 3000 });
  assert.match(off, /off the picture/);
});

test("the density peak sits on the look", () => {
  const grid = buildDensity([{ x: 0.1, y: 0.8, w: 1 }], 30, 30, 2);
  let peak = 0;
  let peakIndex = 0;
  for (let index = 0; index < grid.length; index += 1) {
    if (grid[index] > peak) {
      peak = grid[index];
      peakIndex = index;
    }
  }
  const x = peakIndex % 30;
  const y = Math.floor(peakIndex / 30);
  assert.ok(Math.abs(x - 0.1 * 29) <= 1);
  assert.ok(Math.abs(y - 0.8 * 29) <= 1);
});
