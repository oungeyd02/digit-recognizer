// Shrink the drawing to 20px, centre it by mass in 28x28 (the format of the training data).
function prepare(g, size) {
  let x0 = size, y0 = size, x1 = -1, y1 = -1;
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) if (g[y * size + x] > 0.1) {
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  if (x1 < 0) return null;
  const scale = Math.max(x1 - x0 + 1, y1 - y0 + 1) / 20;
  const w = Math.max(1, Math.round((x1 - x0 + 1) / scale)), h = Math.max(1, Math.round((y1 - y0 + 1) / scale));
  const small = [];
  let mass = 0, mx = 0, my = 0;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    let sum = 0, n = 0;
    for (let v = Math.floor(y0 + y * scale); v < Math.min(size, y0 + (y + 1) * scale); v++)
      for (let u = Math.floor(x0 + x * scale); u < Math.min(size, x0 + (x + 1) * scale); u++) { sum += g[v * size + u]; n++; }
    const val = n ? sum / n : 0;
    small.push([x, y, val]); mass += val; mx += x * val; my += y * val;
  }
  const dx = Math.round(14 - mx / mass), dy = Math.round(14 - my / mass);
  const out = new Array(784).fill(0);
  for (const [x, y, v] of small) {
    const px = x + dx, py = y + dy;
    if (px >= 0 && px < 28 && py >= 0 && py < 28) out[py * 28 + px] = v;
  }
  return out;
}

function predict(x, { w1, b1, w2, b2 }) {
  const hidden = b1.map((b, j) => Math.max(0, x.reduce((s, v, i) => s + v * w1[i][j], b)));
  const scores = b2.map((b, k) => hidden.reduce((s, v, j) => s + v * w2[j][k], b));
  const top = Math.max(...scores);
  const exp = scores.map(s => Math.exp(s - top));
  const total = exp.reduce((a, b) => a + b);
  return exp.map(e => e / total);
}
if (typeof module !== "undefined") module.exports = { prepare, predict };
