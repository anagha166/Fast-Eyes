import assert from "node:assert/strict";
import test from "node:test";
import { featuresFrom } from "./features.js";
import { fitRidge, meanError } from "./regression.js";

const LEFT = { outer: 33, inner: 133, top: 159, bottom: 145, iris: [468, 469, 470, 471, 472] };
const RIGHT = { outer: 263, inner: 362, top: 386, bottom: 374, iris: [473, 474, 475, 476, 477] };

function face({ leftCenter, rightCenter, leftIris, rightIris, blink = false }) {
  const landmarks = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5 }));
  const place = (ids, center, iris) => {
    const lid = blink ? 0.0004 : 0.008;
    landmarks[ids.outer] = { x: center.x - 0.02, y: center.y };
    landmarks[ids.inner] = { x: center.x + 0.02, y: center.y };
    landmarks[ids.top] = { x: center.x, y: center.y - lid };
    landmarks[ids.bottom] = { x: center.x, y: center.y + lid };
    for (const id of ids.iris) landmarks[id] = { ...iris };
  };
  place(LEFT, leftCenter, leftIris);
  place(RIGHT, rightCenter, rightIris);
  return landmarks;
}

const centered = {
  leftCenter: { x: 0.4, y: 0.45 },
  rightCenter: { x: 0.6, y: 0.45 },
  leftIris: { x: 0.4, y: 0.45 },
  rightIris: { x: 0.6, y: 0.45 },
};

test("a blink drops the sample and an iris shift shows up", () => {
  const still = featuresFrom(face(centered));
  const shifted = featuresFrom(face({ ...centered, leftIris: { x: 0.41, y: 0.45 }, rightIris: { x: 0.61, y: 0.45 } }));
  assert.equal(still.length, 7);
  assert.ok(shifted[0] > still[0]);
  assert.equal(featuresFrom(face({ ...centered, blink: true })), null);
});

test("a linear gaze fit lands on the calibration dots", () => {
  const samples = [];
  for (let step = 0; step < 9; step += 1) {
    const gaze = (step - 4) * 0.01;
    samples.push({
      features: [gaze, gaze * 0.3, gaze, gaze * 0.3, 0.5, 0.45, 0.2],
      x: 400 + gaze * 8000,
      y: 300 + gaze * 4000,
    });
  }
  const model = fitRidge(samples, 0.05);
  assert.ok(meanError(model, samples) < 8);
});
