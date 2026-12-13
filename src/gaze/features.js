const LEFT = { outer: 33, inner: 133, top: 159, bottom: 145, iris: [468, 469, 470, 471, 472] };
const RIGHT = { outer: 263, inner: 362, top: 386, bottom: 374, iris: [473, 474, 475, 476, 477] };

/**
 * Iris position inside each eye, plus where the head sits in the frame.
 * The head terms correct a small shift after calibration. They are not a pose model.
 */
export function featuresFrom(landmarks) {
  if (!landmarks || landmarks.length < 478) return null;
  const left = measureEye(landmarks, LEFT);
  const right = measureEye(landmarks, RIGHT);
  if (!left || !right) return null;
  const hx = (left.x + right.x) / 2;
  const hy = (left.y + right.y) / 2;
  const span = Math.hypot(right.x - left.x, right.y - left.y);
  const features = [...left.offset, ...right.offset, hx, hy, span];
  if (!features.every(Number.isFinite)) return null;
  return features;
}

export function averageFeatures(rows) {
  const width = rows[0].length;
  const sums = Array(width).fill(0);
  for (const row of rows) {
    for (let i = 0; i < width; i++) sums[i] += row[i];
  }
  return sums.map((value) => value / rows.length);
}

/** Largest peak-to-peak change in a short window. Low means the gaze is steady. */
export function featureRange(rows) {
  if (!rows.length) return Infinity;
  let max = 0;
  const width = rows[0].length;
  for (let i = 0; i < width; i++) {
    let low = Infinity;
    let high = -Infinity;
    for (const row of rows) {
      low = Math.min(low, row[i]);
      high = Math.max(high, row[i]);
    }
    max = Math.max(max, high - low);
  }
  return max;
}

export function featureDistance(left, right) {
  let sum = 0;
  for (let i = 0; i < left.length; i++) {
    const delta = left[i] - right[i];
    sum += delta * delta;
  }
  return Math.sqrt(sum);
}

/** How much the iris features actually changed across calibration dots. */
export function featureSpread(samples) {
  if (samples.length < 2) return 0;
  const rows = samples.map((sample) => sample.features);
  const width = rows[0].length;
  let maxStd = 0;
  for (let i = 0; i < width; i++) {
    const mean = rows.reduce((sum, row) => sum + row[i], 0) / rows.length;
    const variance = rows.reduce((sum, row) => sum + (row[i] - mean) ** 2, 0) / rows.length;
    maxStd = Math.max(maxStd, Math.sqrt(variance));
  }
  return maxStd;
}

function measureEye(landmarks, ids) {
  const outer = landmarks[ids.outer];
  const inner = landmarks[ids.inner];
  const top = landmarks[ids.top];
  const bottom = landmarks[ids.bottom];
  const iris = averagePoint(landmarks, ids.iris);
  if (!outer || !inner || !top || !bottom || !iris) return null;
  const x = (outer.x + inner.x) / 2;
  const y = (top.y + bottom.y) / 2;
  const width = Math.hypot(inner.x - outer.x, inner.y - outer.y);
  const height = Math.abs(bottom.y - top.y);
  if (width < 1e-4 || height < width * 0.18) return null;
  return {
    offset: [(iris.x - x) / width, (iris.y - y) / width],
    x,
    y,
  };
}

function averagePoint(landmarks, ids) {
  let x = 0;
  let y = 0;
  let count = 0;
  for (const id of ids) {
    const point = landmarks[id];
    if (!point || !Number.isFinite(point.x) || !Number.isFinite(point.y)) continue;
    x += point.x;
    y += point.y;
    count += 1;
  }
  if (!count) return null;
  return { x: x / count, y: y / count };
}
