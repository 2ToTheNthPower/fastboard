// Canvas chart engine. No DOM nodes per data point, no SVG — just one
// canvas per card, redrawn on demand. Handles tens of thousands of points
// per chart without breaking a sweat.
"use strict";

const FB_COLORS = [
  "#e8710a", "#12b5cb", "#9334e6", "#e52592", "#7cb342", "#425066",
  "#f9ab00", "#1a73e8", "#d93025", "#188038", "#b31412", "#80868b",
];

// First 12 runs get the curated palette; beyond that, golden-angle hues so
// thousands of runs still get visually distinct, stable colors.
function fbColor(i) {
  if (i < FB_COLORS.length) return FB_COLORS[i];
  const hue = (i * 137.508) % 360;
  return `hsl(${hue.toFixed(1)}, ${i % 2 ? 62 : 45}%, ${42 + (i % 3) * 8}%)`;
}

// "NaN"/"Infinity" arrive as strings (JSON has no non-finite numbers).
function fbNum(v) { return typeof v === "number" ? v : parseFloat(v); }

function niceTicks(lo, hi, n) {
  if (!(isFinite(lo) && isFinite(hi)) || lo === hi) {
    if (!isFinite(lo)) return [];
    return [lo];
  }
  const span = hi - lo;
  const step0 = Math.pow(10, Math.floor(Math.log10(span / n)));
  let step = step0;
  for (const m of [1, 2, 5, 10]) {
    if (span / (step0 * m) <= n) { step = step0 * m; break; }
  }
  const ticks = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) {
    ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  }
  return ticks;
}

function fmtVal(v) {
  if (!isFinite(v)) return String(v);
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) return v.toExponential(3).replace(/\.?0+e/, "e");
  if (Number.isInteger(v) && a < 1e5) return String(v);
  return String(+v.toPrecision(5));
}

function fmtStep(v) {
  const a = Math.abs(v);
  if (a >= 1e6) return (v / 1e6).toPrecision(3) + "M";
  if (a >= 1e4) return (v / 1e3).toPrecision(3) + "k";
  return fmtVal(Math.round(v * 100) / 100);
}

function fmtWall(secs) {
  const d = new Date(secs * 1000);
  return d.toLocaleDateString(undefined, { month: "short", day: "numeric" }) +
    " " + d.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit" });
}

function fmtRelative(hours) {
  if (Math.abs(hours) < 1 / 60) return Math.round(hours * 3600) + "s";
  if (Math.abs(hours) < 1) return Math.round(hours * 60) + "m";
  return +hours.toPrecision(3) + "h";
}

// Debiased exponential moving average, identical to TensorBoard's smoothing.
function fbSmooth(values, weight) {
  const out = new Array(values.length);
  let last = 0, debias = 0;
  for (let i = 0; i < values.length; i++) {
    const v = values[i];
    if (!isFinite(v)) { out[i] = v; continue; }
    last = last * weight + (1 - weight) * v;
    debias = debias * weight + (1 - weight);
    out[i] = last / debias;
  }
  return out;
}

const FB_MARGIN = { top: 8, right: 10, bottom: 22, left: 48 };

class LineChart {
  // opts: { height, onZoom(minStep, maxStep | null), onHover(info | null) }
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.opts = opts;
    this.series = [];       // [{name, color, points: [{x, step, wt, y}], total}]
    this.xType = "step";
    this.logY = false;
    this.smoothing = 0;
    this.height = opts.height || 200;
    this.zoomed = false;
    this.yDomainOverride = null;
    this.drag = null;
    this.hoverX = null;

    canvas.addEventListener("mousemove", (e) => this._mouse(e));
    canvas.addEventListener("mouseleave", () => {
      this.hoverX = null;
      this.drag = null;
      if (this.opts.onHover) this.opts.onHover(null);
      this.render();
    });
    canvas.addEventListener("mousedown", (e) => {
      this.drag = { x0: e.offsetX, y0: e.offsetY, x1: e.offsetX, y1: e.offsetY };
    });
    canvas.addEventListener("mouseup", (e) => this._dragEnd(e));
    canvas.addEventListener("dblclick", () => {
      this.zoomed = false;
      this.yDomainOverride = null;
      if (this.opts.onZoom) this.opts.onZoom(null, null);
    });
  }

  // raw: {name, color, points: [[wall_time, step, value], ...], total}
  setSeries(rawList, { xType, smoothing, logY, startTimes }) {
    this.xType = xType;
    this.smoothing = smoothing;
    this.logY = logY;
    this.series = rawList.map((s) => {
      const start = (startTimes && startTimes[s.name]) || (s.points[0] ? fbNum(s.points[0][0]) : 0);
      const points = s.points.map((p) => {
        const wt = fbNum(p[0]), step = p[1], y = fbNum(p[2]);
        const x = xType === "step" ? step : xType === "wall" ? wt : (wt - start) / 3600;
        return { x, step, wt, y };
      });
      const smooth = fbSmooth(points.map((p) => p.y), smoothing);
      points.forEach((p, i) => (p.ys = smooth[i]));
      return { name: s.name, color: s.color, points, total: s.total };
    });
    this.render();
  }

  _domains() {
    let xlo = Infinity, xhi = -Infinity, ylo = Infinity, yhi = -Infinity;
    for (const s of this.series) {
      for (const p of s.points) {
        if (isFinite(p.x)) { xlo = Math.min(xlo, p.x); xhi = Math.max(xhi, p.x); }
        for (const y of [p.y, this.smoothing > 0 ? p.ys : p.y]) {
          if (!isFinite(y)) continue;
          if (this.logY && y <= 0) continue;
          ylo = Math.min(ylo, y); yhi = Math.max(yhi, y);
        }
      }
    }
    if (!isFinite(xlo)) { xlo = 0; xhi = 1; }
    if (!isFinite(ylo)) { ylo = 0; yhi = 1; }
    if (xlo === xhi) { xlo -= 0.5; xhi += 0.5; }
    if (this.yDomainOverride) { [ylo, yhi] = this.yDomainOverride; }
    else if (ylo === yhi) { ylo -= Math.abs(ylo) * 0.1 || 0.5; yhi += Math.abs(yhi) * 0.1 || 0.5; }
    else {
      const pad = (yhi - ylo) * 0.05;
      if (!this.logY) { ylo -= pad; yhi += pad; }
    }
    return { xlo, xhi, ylo, yhi };
  }

  _scales() {
    const w = this.canvas.clientWidth, h = this.height;
    const { xlo, xhi, ylo, yhi } = this._domains();
    const px = (x) => FB_MARGIN.left + ((x - xlo) / (xhi - xlo)) * (w - FB_MARGIN.left - FB_MARGIN.right);
    let py;
    if (this.logY) {
      const llo = Math.log10(Math.max(ylo, 1e-300)), lhi = Math.log10(Math.max(yhi, 1e-299));
      py = (y) => {
        const ly = Math.log10(Math.max(y, 1e-300));
        return h - FB_MARGIN.bottom - ((ly - llo) / (lhi - llo || 1)) * (h - FB_MARGIN.top - FB_MARGIN.bottom);
      };
    } else {
      py = (y) => h - FB_MARGIN.bottom - ((y - ylo) / (yhi - ylo)) * (h - FB_MARGIN.top - FB_MARGIN.bottom);
    }
    const xInv = (px_) => xlo + ((px_ - FB_MARGIN.left) / (w - FB_MARGIN.left - FB_MARGIN.right)) * (xhi - xlo);
    return { w, h, xlo, xhi, ylo, yhi, px, py, xInv };
  }

  _fmtX(v) {
    if (this.xType === "step") return fmtStep(v);
    if (this.xType === "wall") return fmtWall(v);
    return fmtRelative(v);
  }

  render() {
    const canvas = this.canvas;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 320;
    const h = this.height;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
      canvas.style.height = h + "px";
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const css = getComputedStyle(document.body);
    const gridColor = css.getPropertyValue("--chart-grid").trim() || "#eee";
    const textColor = css.getPropertyValue("--text-dim").trim() || "#666";
    const S = this._scales();

    // Grid + axes labels
    ctx.font = "10px sans-serif";
    ctx.fillStyle = textColor;
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    let yTicks;
    if (this.logY) {
      yTicks = [];
      const lo = Math.floor(Math.log10(Math.max(S.ylo, 1e-300)));
      const hi = Math.ceil(Math.log10(Math.max(S.yhi, 1e-299)));
      for (let e = lo; e <= hi && yTicks.length < 12; e++) yTicks.push(Math.pow(10, e));
    } else {
      yTicks = niceTicks(S.ylo, S.yhi, 5);
    }
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const t of yTicks) {
      const y = S.py(t);
      if (y < FB_MARGIN.top - 1 || y > h - FB_MARGIN.bottom + 1) continue;
      ctx.beginPath();
      ctx.moveTo(FB_MARGIN.left, y);
      ctx.lineTo(w - FB_MARGIN.right, y);
      ctx.stroke();
      ctx.fillText(fmtVal(t), FB_MARGIN.left - 5, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const t of niceTicks(S.xlo, S.xhi, this.xType === "wall" ? 3 : 5)) {
      const x = S.px(t);
      ctx.beginPath();
      ctx.moveTo(x, FB_MARGIN.top);
      ctx.lineTo(x, h - FB_MARGIN.bottom);
      ctx.stroke();
      ctx.fillText(this._fmtX(t), x, h - FB_MARGIN.bottom + 5);
    }

    // Series
    ctx.save();
    ctx.beginPath();
    ctx.rect(FB_MARGIN.left, FB_MARGIN.top, w - FB_MARGIN.left - FB_MARGIN.right, h - FB_MARGIN.top - FB_MARGIN.bottom);
    ctx.clip();
    for (const s of this.series) {
      if (this.smoothing > 0) {
        this._line(ctx, S, s.points, (p) => p.y, s.color, 1, 0.25);
        this._line(ctx, S, s.points, (p) => p.ys, s.color, 1.6, 1);
      } else {
        this._line(ctx, S, s.points, (p) => p.y, s.color, 1.6, 1);
      }
    }
    ctx.restore();

    // Hover crosshair + dots
    if (this.hoverX != null) {
      ctx.strokeStyle = textColor;
      ctx.globalAlpha = 0.6;
      ctx.beginPath();
      ctx.moveTo(this.hoverX, FB_MARGIN.top);
      ctx.lineTo(this.hoverX, h - FB_MARGIN.bottom);
      ctx.stroke();
      ctx.globalAlpha = 1;
      const dataX = S.xInv(this.hoverX);
      for (const s of this.series) {
        const p = nearestPoint(s.points, dataX);
        if (!p) continue;
        const y = this.smoothing > 0 ? p.ys : p.y;
        if (!isFinite(y)) continue;
        ctx.fillStyle = s.color;
        ctx.beginPath();
        ctx.arc(S.px(p.x), S.py(y), 3, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Drag-zoom rectangle
    if (this.drag && (Math.abs(this.drag.x1 - this.drag.x0) > 4 || Math.abs(this.drag.y1 - this.drag.y0) > 4)) {
      ctx.fillStyle = "rgba(120, 144, 255, 0.18)";
      ctx.strokeStyle = "rgba(120, 144, 255, 0.8)";
      const d = this.drag;
      ctx.fillRect(Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.abs(d.x1 - d.x0), Math.abs(d.y1 - d.y0));
      ctx.strokeRect(Math.min(d.x0, d.x1), Math.min(d.y0, d.y1), Math.abs(d.x1 - d.x0), Math.abs(d.y1 - d.y0));
    }
  }

  _line(ctx, S, points, getY, color, width, alpha) {
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    let pen = false;
    for (const p of points) {
      const y = getY(p);
      if (!isFinite(p.x) || !isFinite(y) || (this.logY && y <= 0)) { pen = false; continue; }
      const X = S.px(p.x), Y = S.py(y);
      if (pen) ctx.lineTo(X, Y);
      else { ctx.moveTo(X, Y); pen = true; }
    }
    ctx.stroke();
    ctx.globalAlpha = 1;
  }

  _mouse(e) {
    if (this.drag) {
      this.drag.x1 = e.offsetX;
      this.drag.y1 = e.offsetY;
      this.render();
      return;
    }
    this.hoverX = e.offsetX;
    this.render();
    if (!this.opts.onHover) return;
    const S = this._scales();
    const dataX = S.xInv(e.offsetX);
    // With many runs, show only the series nearest the cursor (by pixel
    // distance to the cursor's y) — a 1000-row tooltip helps nobody.
    const MAX_ROWS = 16;
    const rows = [];
    for (const s of this.series) {
      const p = nearestPoint(s.points, dataX);
      if (!p) continue;
      const y = this.smoothing > 0 ? p.ys : p.y;
      const dy = isFinite(y) ? Math.abs(S.py(y) - e.offsetY) : Infinity;
      rows.push({ name: s.name, color: s.color, point: p, dy });
    }
    const total = rows.length;
    rows.sort((a, b) => a.dy - b.dy);
    const shown = rows.slice(0, MAX_ROWS);
    if (shown.length) shown[0].closest = true;
    this.opts.onHover(shown.length ? {
      rows: shown,
      omitted: total - shown.length,
      clientX: e.clientX,
      clientY: e.clientY,
      smoothing: this.smoothing,
    } : null);
  }

  _dragEnd(e) {
    const d = this.drag;
    this.drag = null;
    if (!d || (Math.abs(d.x1 - d.x0) < 8 && Math.abs(d.y1 - d.y0) < 8)) {
      this.render();
      return;
    }
    const S = this._scales();
    const xa = S.xInv(Math.min(d.x0, d.x1));
    const xb = S.xInv(Math.max(d.x0, d.x1));
    // Y zoom is local; X zoom triggers a windowed refetch when x-axis is step.
    if (Math.abs(d.y1 - d.y0) > 8) {
      const yScaleInv = (py) => {
        if (this.logY) {
          const llo = Math.log10(Math.max(S.ylo, 1e-300)), lhi = Math.log10(Math.max(S.yhi, 1e-299));
          const frac = (this.height - FB_MARGIN.bottom - py) / (this.height - FB_MARGIN.top - FB_MARGIN.bottom);
          return Math.pow(10, llo + frac * (lhi - llo));
        }
        const frac = (this.height - FB_MARGIN.bottom - py) / (this.height - FB_MARGIN.top - FB_MARGIN.bottom);
        return S.ylo + frac * (S.yhi - S.ylo);
      };
      this.yDomainOverride = [yScaleInv(Math.max(d.y0, d.y1)), yScaleInv(Math.min(d.y0, d.y1))];
    }
    this.zoomed = true;
    if (this.opts.onZoom && this.xType === "step") {
      this.opts.onZoom(Math.floor(xa), Math.ceil(xb));
    } else {
      // Non-step axes: clip locally by filtering is complex; just y-zoom.
      this.render();
    }
  }
}

// Binary search the nearest point by x (points sorted by x for step axis;
// monotone enough for the others).
function nearestPoint(points, x) {
  if (!points.length) return null;
  let lo = 0, hi = points.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (points[mid].x < x) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(points[lo - 1].x - x) < Math.abs(points[lo].x - x)) lo--;
  return points[lo];
}

// Ridgeline ("offset") histogram view, like TensorBoard's Histograms tab.
class HistogramChart {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.height = opts.height || 200;
    this.steps = [];   // [{step, wall_time, buckets: [[l,r,c],...]}]
    this.color = "#e8710a";
    this.hover = null;
    canvas.addEventListener("mousemove", (e) => {
      this.hover = e.offsetY;
      this.render();
    });
    canvas.addEventListener("mouseleave", () => { this.hover = null; this.render(); });
  }

  setData(steps, color) {
    // Show at most ~50 ridges, evenly thinned, newest at front-bottom.
    const MAX = 50;
    let s = steps;
    if (s.length > MAX) {
      const stride = s.length / MAX;
      const picked = [];
      for (let i = 0; i < MAX; i++) picked.push(s[Math.floor(i * stride)]);
      picked[MAX - 1] = s[s.length - 1];
      s = picked;
    }
    this.steps = s;
    this.color = color;
    this.render();
  }

  render() {
    const canvas = this.canvas;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 320, h = this.height;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr; canvas.height = h * dpr;
      canvas.style.height = h + "px";
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (!this.steps.length) return;
    const css = getComputedStyle(document.body);
    const textColor = css.getPropertyValue("--text-dim").trim() || "#666";

    const ML = 44, MR = 10, MT = 6, MB = 18;
    let xlo = Infinity, xhi = -Infinity, cmax = 0;
    for (const s of this.steps) {
      for (const b of s.buckets) {
        const l = fbNum(b[0]), r = fbNum(b[1]);
        if (isFinite(l)) xlo = Math.min(xlo, l);
        if (isFinite(r)) xhi = Math.max(xhi, r);
        const dens = b[2] / Math.max(r - l, 1e-12);
        if (isFinite(dens)) cmax = Math.max(cmax, dens);
      }
    }
    if (!isFinite(xlo)) return;
    if (xlo === xhi) { xlo -= 0.5; xhi += 0.5; }
    const px = (x) => ML + ((x - xlo) / (xhi - xlo)) * (w - ML - MR);

    const n = this.steps.length;
    const ridgeH = Math.min(60, (h - MT - MB) * 0.55);
    const baseSpan = h - MT - MB - ridgeH;
    const baseY = (i) => MT + ridgeH + (n === 1 ? baseSpan / 2 : (i / (n - 1)) * baseSpan);

    let hoverIdx = -1;
    if (this.hover != null) {
      let best = Infinity;
      for (let i = 0; i < n; i++) {
        const d = Math.abs(baseY(i) - this.hover);
        if (d < best) { best = d; hoverIdx = i; }
      }
    }

    // Back-to-front: oldest (top) first.
    const panel = css.getPropertyValue("--panel").trim() || "#fff";
    for (let i = 0; i < n; i++) {
      const s = this.steps[i];
      const y0 = baseY(i);
      ctx.beginPath();
      ctx.moveTo(px(xlo), y0);
      for (const b of s.buckets) {
        const l = fbNum(b[0]), r = fbNum(b[1]);
        const dens = b[2] / Math.max(r - l, 1e-12);
        const yh = (dens / (cmax || 1)) * ridgeH;
        ctx.lineTo(px(Math.max(l, xlo)), y0 - yh);
        ctx.lineTo(px(Math.min(r, xhi)), y0 - yh);
      }
      ctx.lineTo(px(xhi), y0);
      ctx.closePath();
      const hot = i === hoverIdx;
      ctx.fillStyle = hot ? this.color : panel;
      ctx.globalAlpha = hot ? 0.9 : 0.85;
      ctx.fill();
      ctx.globalAlpha = 1;
      ctx.strokeStyle = this.color;
      ctx.lineWidth = hot ? 1.6 : 0.7;
      ctx.stroke();
    }

    // Axis labels
    ctx.font = "10px sans-serif";
    ctx.fillStyle = textColor;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const t of niceTicks(xlo, xhi, 5)) {
      ctx.fillText(fmtVal(t), px(t), h - MB + 4);
    }
    // Step labels for first/last/hovered ridge
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const label = (i) => {
      ctx.fillText(fmtStep(this.steps[i].step), ML - 5, baseY(i));
    };
    label(0);
    if (n > 1) label(n - 1);
    if (hoverIdx > 0 && hoverIdx < n - 1) label(hoverIdx);
  }
}

// Percentile-band view, like TensorBoard's Distributions tab. Bands at the
// same basis points TB uses (maxima of the normal CDF at integer sigmas).
const FB_PERCENTILES = [0, 0.0668, 0.1587, 0.3085, 0.5, 0.6915, 0.8413, 0.9332, 1.0];

function histPercentiles(buckets) {
  const total = buckets.reduce((a, b) => a + b[2], 0);
  if (total <= 0) return null;
  const out = [];
  let acc = 0, bi = 0;
  for (const p of FB_PERCENTILES) {
    const target = p * total;
    while (bi < buckets.length && acc + buckets[bi][2] < target) {
      acc += buckets[bi][2];
      bi++;
    }
    if (bi >= buckets.length) {
      out.push(fbNum(buckets[buckets.length - 1][1]));
      continue;
    }
    const [l, r, c] = [fbNum(buckets[bi][0]), fbNum(buckets[bi][1]), buckets[bi][2]];
    const frac = c > 0 ? (target - acc) / c : 0;
    out.push(l + (r - l) * Math.min(Math.max(frac, 0), 1));
  }
  return out;
}

class DistributionChart {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.height = opts.height || 200;
    this.steps = [];
    this.color = "#e8710a";
  }

  setData(steps, color) {
    this.steps = steps;
    this.color = color;
    this.render();
  }

  render() {
    const canvas = this.canvas;
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 320, h = this.height;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr; canvas.height = h * dpr;
      canvas.style.height = h + "px";
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const rows = this.steps
      .map((s) => ({ step: s.step, pct: histPercentiles(s.buckets) }))
      .filter((r) => r.pct);
    if (!rows.length) return;
    const css = getComputedStyle(document.body);
    const gridColor = css.getPropertyValue("--chart-grid").trim() || "#eee";
    const textColor = css.getPropertyValue("--text-dim").trim() || "#666";

    let xlo = rows[0].step, xhi = rows[rows.length - 1].step;
    if (xlo === xhi) { xlo -= 0.5; xhi += 0.5; }
    let ylo = Infinity, yhi = -Infinity;
    for (const r of rows) {
      ylo = Math.min(ylo, r.pct[0]);
      yhi = Math.max(yhi, r.pct[r.pct.length - 1]);
    }
    if (ylo === yhi) { ylo -= 0.5; yhi += 0.5; }
    const pad = (yhi - ylo) * 0.05;
    ylo -= pad; yhi += pad;
    const px = (x) => FB_MARGIN.left + ((x - xlo) / (xhi - xlo)) * (w - FB_MARGIN.left - FB_MARGIN.right);
    const py = (y) => h - FB_MARGIN.bottom - ((y - ylo) / (yhi - ylo)) * (h - FB_MARGIN.top - FB_MARGIN.bottom);

    ctx.font = "10px sans-serif";
    ctx.strokeStyle = gridColor;
    ctx.fillStyle = textColor;
    ctx.textAlign = "right"; ctx.textBaseline = "middle";
    for (const t of niceTicks(ylo, yhi, 5)) {
      ctx.beginPath(); ctx.moveTo(FB_MARGIN.left, py(t)); ctx.lineTo(w - FB_MARGIN.right, py(t)); ctx.stroke();
      ctx.fillText(fmtVal(t), FB_MARGIN.left - 5, py(t));
    }
    ctx.textAlign = "center"; ctx.textBaseline = "top";
    for (const t of niceTicks(xlo, xhi, 5)) {
      ctx.fillText(fmtStep(t), px(t), h - FB_MARGIN.bottom + 5);
    }

    // Nested bands: (0,8) (1,7) (2,6) (3,5), median line 4.
    for (let b = 0; b < 4; b++) {
      ctx.beginPath();
      rows.forEach((r, i) => {
        const X = px(r.step), Y = py(r.pct[b]);
        if (i === 0) ctx.moveTo(X, Y); else ctx.lineTo(X, Y);
      });
      for (let i = rows.length - 1; i >= 0; i--) {
        ctx.lineTo(px(rows[i].step), py(rows[i].pct[8 - b]));
      }
      ctx.closePath();
      ctx.fillStyle = this.color;
      ctx.globalAlpha = 0.16;
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    ctx.strokeStyle = this.color;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    rows.forEach((r, i) => {
      const X = px(r.step), Y = py(r.pct[4]);
      if (i === 0) ctx.moveTo(X, Y); else ctx.lineTo(X, Y);
    });
    ctx.stroke();
  }
}
