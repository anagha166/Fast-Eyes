export const STUDY_MS = 20_000;
export const MIN_STUDY_MS = 4_000;

export function createStudy() {
  let startedAt = 0;
  let last = 0;
  let onImageMs = 0;
  let awayMs = 0;
  const hits = [];

  return {
    start(now) {
      startedAt = now;
      last = now;
      onImageMs = 0;
      awayMs = 0;
      hits.length = 0;
    },
    sample(gaze, rect, now) {
      const dt = Math.min(100, Math.max(0, now - last));
      last = now;
      if (dt === 0) return;
      const point = pointOnImage(gaze, rect);
      if (!point) {
        awayMs += dt;
        return;
      }
      onImageMs += dt;
      hits.push({ x: point.x, y: point.y, w: dt, t: now - startedAt });
    },
    elapsed(now) {
      return Math.max(0, now - startedAt);
    },
    remaining(now) {
      return Math.max(0, STUDY_MS - (now - startedAt));
    },
    finished(now) {
      return now - startedAt >= STUDY_MS;
    },
    snapshot() {
      return {
        hits: hits.map((hit) => ({ x: hit.x, y: hit.y, w: hit.w, t: hit.t })),
        onImageMs,
        awayMs,
      };
    },
  };
}

export function pointOnImage(gaze, rect) {
  if (!gaze || !rect || rect.width < 2 || rect.height < 2) return null;
  const x = (gaze.x - rect.left) / rect.width;
  const y = (gaze.y - rect.top) / rect.height;
  if (x < 0 || y < 0 || x > 1 || y > 1) return null;
  return { x, y };
}

export function describeLook(snapshot) {
  const on = Math.round(snapshot.onImageMs / 1000);
  const away = Math.round(snapshot.awayMs / 1000);
  const time = `On the picture for ${seconds(on)}, away for ${seconds(away)}.`;
  if (!snapshot.hits.length || snapshot.onImageMs < 150) {
    return `Looking stayed off the picture. ${time}`;
  }
  let x = 0;
  let y = 0;
  let weight = 0;
  for (const hit of snapshot.hits) {
    const share = hit.w ?? 1;
    x += hit.x * share;
    y += hit.y * share;
    weight += share;
  }
  return `Most of the looking stayed ${placeName(x / weight, y / weight)}. ${time}`;
}

function seconds(count) {
  return `${count} second${count === 1 ? "" : "s"}`;
}

function placeName(x, y) {
  const col = x < 0.34 ? "left" : x > 0.66 ? "right" : "middle";
  const row = y < 0.34 ? "upper" : y > 0.66 ? "lower" : "middle";
  if (row === "middle" && col === "middle") return "in the middle";
  if (col === "middle") return `in the ${row} part`;
  if (row === "middle") return `on the ${col}`;
  return `in the ${row} ${col}`;
}

export function buildDensity(hits, cols, rows, sigma) {
  const grid = new Float32Array(cols * rows);
  const radius = Math.max(1, Math.ceil(sigma * 3));
  const denom = 2 * sigma * sigma;
  for (const hit of hits) {
    const weight = hit.w ?? 1;
    if (weight <= 0) continue;
    const cx = hit.x * (cols - 1);
    const cy = hit.y * (rows - 1);
    const x0 = Math.max(0, Math.floor(cx - radius));
    const x1 = Math.min(cols - 1, Math.ceil(cx + radius));
    const y0 = Math.max(0, Math.floor(cy - radius));
    const y1 = Math.min(rows - 1, Math.ceil(cy + radius));
    for (let y = y0; y <= y1; y += 1) {
      for (let x = x0; x <= x1; x += 1) {
        const dx = x - cx;
        const dy = y - cy;
        grid[y * cols + x] += weight * Math.exp(-(dx * dx + dy * dy) / denom);
      }
    }
  }
  return grid;
}

export function paintHeat(canvas, hits) {
  const bounds = canvas.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const width = Math.max(1, Math.round(bounds.width * dpr));
  const height = Math.max(1, Math.round(bounds.height * dpr));
  canvas.width = width;
  canvas.height = height;
  const cols = 96;
  const rows = Math.max(24, Math.round(cols * (height / Math.max(1, width))));
  const grid = buildDensity(hits, cols, rows, cols * 0.05);
  let max = 0;
  for (let index = 0; index < grid.length; index += 1) {
    if (grid[index] > max) max = grid[index];
  }
  const small = document.createElement("canvas");
  small.width = cols;
  small.height = rows;
  const smallCtx = small.getContext("2d");
  const image = smallCtx.createImageData(cols, rows);
  const data = image.data;
  for (let index = 0; index < grid.length; index += 1) {
    const [red, green, blue, alpha] = heatColor(max ? grid[index] / max : 0);
    const pixel = index * 4;
    data[pixel] = red;
    data[pixel + 1] = green;
    data[pixel + 2] = blue;
    data[pixel + 3] = alpha;
  }
  smallCtx.putImageData(image, 0, 0);
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, width, height);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(small, 0, 0, width, height);
}

const STOPS = [
  [0, 20, 50, 140, 0],
  [0.12, 36, 86, 180, 70],
  [0.4, 28, 168, 156, 130],
  [0.68, 244, 206, 64, 165],
  [1, 176, 42, 32, 200],
];

function heatColor(amount) {
  const t = Math.min(1, Math.max(0, amount));
  let index = 1;
  while (index < STOPS.length - 1 && STOPS[index][0] < t) index += 1;
  const from = STOPS[index - 1];
  const to = STOPS[index];
  const span = to[0] - from[0] || 1;
  const mix = (t - from[0]) / span;
  return [1, 2, 3, 4].map((channel) => Math.round(from[channel] + (to[channel] - from[channel]) * mix));
}
