/**
 * Ridge regression from calibration samples to screen x and y.
 * Features are centered and scaled first: iris offsets are tiny, pixels are not.
 */
export function fitRidge(samples, lambda = 0.08) {
  if (!samples.length) throw new Error("Calibration needs at least one point.");
  const width = samples[0].features.length;
  const mean = Array(width).fill(0);
  for (const sample of samples) {
    for (let i = 0; i < width; i++) mean[i] += sample.features[i];
  }
  for (let i = 0; i < width; i++) mean[i] /= samples.length;

  const variance = Array(width).fill(0);
  for (const sample of samples) {
    for (let i = 0; i < width; i++) {
      const delta = sample.features[i] - mean[i];
      variance[i] += delta * delta;
    }
  }
  const scale = variance.map((value) => {
    const std = Math.sqrt(value / samples.length);
    return std > 1e-6 ? std : 1;
  });

  const normalize = (features) => features.map((value, i) => (value - mean[i]) / scale[i]);
  const rows = samples.map((sample) => [1, ...normalize(sample.features)]);
  const coefX = solveRidge(rows, samples.map((sample) => sample.x), lambda);
  const coefY = solveRidge(rows, samples.map((sample) => sample.y), lambda);

  return {
    predict(features) {
      const row = [1, ...normalize(features)];
      return { x: dot(coefX, row), y: dot(coefY, row) };
    },
  };
}

export function meanError(model, samples) {
  if (!samples.length) return Infinity;
  let sum = 0;
  for (const sample of samples) {
    const predicted = model.predict(sample.features);
    sum += Math.hypot(predicted.x - sample.x, predicted.y - sample.y);
  }
  return sum / samples.length;
}

function solveRidge(rows, targets, lambda) {
  const width = rows[0].length;
  const matrix = Array.from({ length: width }, () => Array(width).fill(0));
  const vector = Array(width).fill(0);
  for (let i = 0; i < rows.length; i++) {
    for (let r = 0; r < width; r++) {
      vector[r] += rows[i][r] * targets[i];
      for (let c = 0; c < width; c++) matrix[r][c] += rows[i][r] * rows[i][c];
    }
  }
  for (let r = 1; r < width; r++) matrix[r][r] += lambda;

  const augmented = matrix.map((row, r) => [...row, vector[r]]);
  for (let col = 0; col < width; col++) {
    let pivot = col;
    for (let r = col + 1; r < width; r++) {
      if (Math.abs(augmented[r][col]) > Math.abs(augmented[pivot][col])) pivot = r;
    }
    const swap = augmented[col];
    augmented[col] = augmented[pivot];
    augmented[pivot] = swap;
    const divisor = augmented[col][col] || 1e-8;
    for (let c = col; c <= width; c++) augmented[col][c] /= divisor;
    for (let r = 0; r < width; r++) {
      if (r === col) continue;
      const factor = augmented[r][col];
      for (let c = col; c <= width; c++) augmented[r][c] -= factor * augmented[col][c];
    }
  }
  return augmented.map((row) => row[width]);
}

function dot(left, right) {
  let sum = 0;
  for (let i = 0; i < left.length; i++) sum += left[i] * right[i];
  return sum;
}
