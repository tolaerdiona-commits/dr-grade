// Browser port of dr_grade.preprocess.preprocess (Ben Graham off, as in training):
// crop black borders -> pad to square -> resize. Mirrors the OpenCV operations the
// Python code uses (RGB2GRAY, INTER_AREA to shrink, INTER_CUBIC to enlarge), so the
// model sees the same pixels as in evaluation; tests/test_space.py checks the parity.
// Images are {data: Uint8Array RGB (h*w*3), width, height}. No DOM access here.

export function rgbaToRgb(rgba, width, height) {
  const data = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; i < width * height; i++, j += 4) {
    data[i * 3] = rgba[j];
    data[i * 3 + 1] = rgba[j + 1];
    data[i * 3 + 2] = rgba[j + 2];
  }
  return { data, width, height };
}

// cv2.cvtColor(RGB2GRAY) for uint8: fixed-point weights, 14-bit shift with rounding.
function gray(r, g, b) {
  return (r * 4899 + g * 9617 + b * 1868 + 8192) >> 14;
}

export function cropBlackBorders(img, threshold = 10) {
  const { data, width, height } = img;
  let top = height, bottom = -1, left = width, right = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 3;
      if (gray(data[i], data[i + 1], data[i + 2]) > threshold) {
        if (y < top) top = y;
        if (y > bottom) bottom = y;
        if (x < left) left = x;
        if (x > right) right = x;
      }
    }
  }
  if (bottom < 0) return img; // all black: unchanged, like the Python version
  const w = right - left + 1, h = bottom - top + 1;
  const out = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) {
    const src = ((top + y) * width + left) * 3;
    out.set(data.subarray(src, src + w * 3), y * w * 3);
  }
  return { data: out, width: w, height: h };
}

export function padToSquare(img) {
  const { data, width, height } = img;
  const size = Math.max(width, height);
  const top = (size - height) >> 1, left = (size - width) >> 1;
  const out = new Uint8Array(size * size * 3); // black
  for (let y = 0; y < height; y++) {
    out.set(data.subarray(y * width * 3, (y + 1) * width * 3), ((top + y) * size + left) * 3);
  }
  return { data: out, width: size, height: size };
}

// Per-axis taps [srcIndex, weight] for each output index.
function areaTaps(src, dst) {
  // OpenCV computeResizeAreaTab: exact fractional pixel coverage.
  const scale = src / dst, taps = [];
  for (let d = 0; d < dst; d++) {
    const f1 = d * scale, f2 = f1 + scale, cell = Math.min(scale, src - f1);
    const s2 = Math.min(Math.floor(f2), src - 1);
    const s1 = Math.min(Math.ceil(f1), s2);
    const t = [];
    if (s1 - f1 > 1e-3) t.push([s1 - 1, (s1 - f1) / cell]);
    for (let s = s1; s < s2; s++) t.push([s, 1 / cell]);
    if (f2 - s2 > 1e-3) t.push([s2, Math.min(Math.min(f2 - s2, 1), cell) / cell]);
    taps.push(t);
  }
  return taps;
}

function cubicTaps(src, dst) {
  // OpenCV INTER_CUBIC: A = -0.75, pixel-centre alignment, edge pixels replicated.
  const A = -0.75, scale = src / dst, taps = [];
  for (let d = 0; d < dst; d++) {
    const fx = (d + 0.5) * scale - 0.5, s = Math.floor(fx), x = fx - s;
    const w0 = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    const w1 = ((A + 2) * x - (A + 3)) * x * x + 1;
    const w2 = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    const ws = [w0, w1, w2, 1 - w0 - w1 - w2];
    taps.push(ws.map((w, k) => [Math.min(Math.max(s - 1 + k, 0), src - 1), w]));
  }
  return taps;
}

function roundHalfEven(v) {
  const r = Math.round(v);
  return Math.abs(v % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

export function resize(img, size) {
  const { data, width, height } = img;
  const shrink = Math.max(width, height) > size;
  const tapsFor = shrink ? areaTaps : cubicTaps;
  const tx = tapsFor(width, size), ty = tapsFor(height, size);
  const rows = new Float32Array(height * size * 3); // horizontal pass
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < size; x++) {
      let r = 0, g = 0, b = 0;
      for (const [s, w] of tx[x]) {
        const i = (y * width + s) * 3;
        r += data[i] * w; g += data[i + 1] * w; b += data[i + 2] * w;
      }
      const o = (y * size + x) * 3;
      rows[o] = r; rows[o + 1] = g; rows[o + 2] = b;
    }
  }
  const out = new Uint8Array(size * size * 3); // vertical pass
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let r = 0, g = 0, b = 0;
      for (const [s, w] of ty[y]) {
        const i = (s * size + x) * 3;
        r += rows[i] * w; g += rows[i + 1] * w; b += rows[i + 2] * w;
      }
      const o = (y * size + x) * 3;
      out[o] = clamp255(roundHalfEven(r));
      out[o + 1] = clamp255(roundHalfEven(g));
      out[o + 2] = clamp255(roundHalfEven(b));
    }
  }
  return { data: out, width: size, height: size };
}

function clamp255(v) {
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

export function preprocess(img, size) {
  return resize(padToSquare(cropBlackBorders(img)), size);
}

// HWC uint8 -> CHW float32 in [0, 255]; normalisation happens inside the ONNX graph.
export function toCHW(img) {
  const { data, width, height } = img, n = width * height;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    out[i] = data[i * 3];
    out[n + i] = data[i * 3 + 1];
    out[2 * n + i] = data[i * 3 + 2];
  }
  return out;
}

// numpy.digitize(score, thresholds): number of thresholds <= score.
export function applyThresholds(score, thresholds) {
  return thresholds.filter((t) => score >= t).length;
}

// dr_grade.heads.corn_grades: the number of k with P(grade > k) > 0.5.
export function cornGrade(cumprobs) {
  return Array.from(cumprobs).filter((p) => p > 0.5).length;
}

// dr_grade.plots.overlay_cam: tint blue where the CAM is high. Returns RGBA for a canvas.
export function overlayCam(img, cam, maxAlpha = 0.75, color = [0x33, 0x8c, 0xed]) {
  const n = img.width * img.height, out = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    const a = Math.min(Math.max(cam[i], 0), 1) * maxAlpha;
    for (let c = 0; c < 3; c++) {
      out[i * 4 + c] = Math.trunc(img.data[i * 3 + c] * (1 - a) + color[c] * a);
    }
    out[i * 4 + 3] = 255;
  }
  return out;
}
