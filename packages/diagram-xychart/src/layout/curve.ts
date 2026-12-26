// cspell:words Fritsch tridiagonal
/**
 * XY chart line curves (#9550): one run of plotted points in, a polyline along the independent
 * data axis out (x when vertical, y when horizontal). `linear` is the existing straight path;
 * the other curves sample the named interpolation between the points. A point's independent-axis
 * coordinate is `u` and its value-axis coordinate is `v`, so one shape serves both orientations.
 *
 * The curves are new in v13 (v12 drew only straight segments), so there is no v12 oracle: the
 * shapes follow the standard definitions, and the sampled path stays clipped to the plot box and
 * serves as the line obstacle for label collision avoidance.
 */
import type { XyChartCurve } from '../config.ts';
import type { Point } from './types.ts';

/** Samples per curve segment; step curves keep their exact corners. */
const SAMPLES = 16;

interface UVPoint {
  readonly u: number;
  readonly v: number;
}

const toUV = (p: Point, horizontal: boolean): UVPoint =>
  horizontal ? { u: p.y, v: p.x } : { u: p.x, v: p.y };

const fromUV = (p: UVPoint, horizontal: boolean): Point =>
  horizontal ? { x: p.v, y: p.u } : { x: p.u, y: p.v };

/** Turns a run of plotted points into a polyline for `curve`, in screen coordinates. */
export function curvePoints(
  run: readonly Point[],
  curve: XyChartCurve,
  horizontal: boolean
): Point[] {
  if (curve === 'linear' || run.length < 2) return [...run];
  const uv = run.map((p) => toUV(p, horizontal));
  const shaped = shape(uv, curve);
  return shaped.map((p) => fromUV(p, horizontal));
}

function shape(uv: readonly UVPoint[], curve: Exclude<XyChartCurve, 'linear'>): UVPoint[] {
  switch (curve) {
    case 'step':
    case 'stepBefore':
    case 'stepAfter':
      return stepPoints(uv, curve);
    case 'monotoneX':
      return monotonePoints(uv);
    case 'natural':
      return naturalPoints(uv);
    case 'catmullRom':
      return sample(uv, (points, i, t) => catmullAt(points, i, t));
    case 'basis':
      return basisPoints(uv);
  }
}

/** Step curves: exact corners, with the step along the independent axis. */
function stepPoints(
  points: readonly UVPoint[],
  kind: 'step' | 'stepBefore' | 'stepAfter'
): UVPoint[] {
  const out: UVPoint[] = [points[0]!];
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1]!;
    const b = points[i]!;
    if (kind === 'step') {
      const mid = (a.u + b.u) / 2;
      out.push({ u: mid, v: a.v }, { u: mid, v: b.v });
    } else if (kind === 'stepBefore') {
      out.push({ u: a.u, v: b.v });
    } else {
      out.push({ u: b.u, v: a.v });
    }
    if (kind !== 'step') out.push(b);
  }
  if (kind === 'step') out.push(points[points.length - 1]!);
  return out;
}

/** A run whose `u` values strictly rise or fall (needed by the function-style curves). */
function strictlyOrdered(points: readonly UVPoint[]): boolean {
  let direction = 0;
  for (let i = 1; i < points.length; i++) {
    const step = Math.sign(points[i]!.u - points[i - 1]!.u);
    if (step === 0 || (direction !== 0 && step !== direction)) return false;
    direction = step;
  }
  return true;
}

function sample(
  points: readonly UVPoint[],
  at: (points: readonly UVPoint[], i: number, t: number) => UVPoint
): UVPoint[] {
  const out: UVPoint[] = [points[0]!];
  for (let i = 0; i + 1 < points.length; i++)
    for (let s = 1; s <= SAMPLES; s++) out.push(at(points, i, s / SAMPLES));
  return out;
}

/** Cubic Hermite interpolation on `[a.u, b.u]` with tangents `ma` and `mb`. */
function hermite(a: UVPoint, b: UVPoint, ma: number, mb: number, t: number): UVPoint {
  const h = b.u - a.u;
  const t2 = t * t;
  const t3 = t2 * t;
  const h00 = 2 * t3 - 3 * t2 + 1;
  const h10 = t3 - 2 * t2 + t;
  const h01 = -2 * t3 + 3 * t2;
  const h11 = t3 - t2;
  return {
    u: a.u + t * h,
    v: h00 * a.v + h10 * h * ma + h01 * b.v + h11 * h * mb,
  };
}

/** Fritsch-Carlson tangents: monotone between monotone points, so no overshoot. */
function monotoneTangents(points: readonly UVPoint[]): number[] {
  const n = points.length;
  const h: number[] = [];
  const d: number[] = [];
  for (let i = 0; i + 1 < n; i++) {
    h.push(points[i + 1]!.u - points[i]!.u);
    d.push((points[i + 1]!.v - points[i]!.v) / h[i]!);
  }
  const m = new Array<number>(n);
  m[0] = d[0]!;
  m[n - 1] = d[n - 2]!;
  for (let i = 1; i + 1 < n; i++) {
    const a = d[i - 1]!;
    const b = d[i]!;
    if (a * b <= 0) {
      m[i] = 0;
    } else {
      const w1 = 2 * h[i]! + h[i - 1]!;
      const w2 = h[i]! + 2 * h[i - 1]!;
      m[i] = (w1 + w2) / (w1 / a + w2 / b);
    }
  }
  return m;
}

function monotonePoints(points: readonly UVPoint[]): UVPoint[] {
  if (!strictlyOrdered(points)) return [...points];
  const m = monotoneTangents(points);
  return sample(points, (pts, i, t) => hermite(pts[i]!, pts[i + 1]!, m[i]!, m[i + 1]!, t));
}

/** Natural cubic spline: zero curvature at both ends, solved by the tridiagonal algorithm. */
function naturalMoments(points: readonly UVPoint[]): { h: number[]; m: number[] } {
  const n = points.length;
  const h: number[] = [];
  for (let i = 0; i + 1 < n; i++) h.push(points[i + 1]!.u - points[i]!.u);
  const a = new Array<number>(n).fill(0);
  const b = new Array<number>(n).fill(1);
  const c = new Array<number>(n).fill(0);
  const r = new Array<number>(n).fill(0);
  for (let i = 1; i + 1 < n; i++) {
    a[i] = h[i - 1]!;
    b[i] = 2 * (h[i - 1]! + h[i]!);
    c[i] = h[i]!;
    r[i] =
      6 *
      ((points[i + 1]!.v - points[i]!.v) / h[i]! - (points[i]!.v - points[i - 1]!.v) / h[i - 1]!);
  }
  for (let i = 1; i < n; i++) {
    const w = a[i]! / b[i - 1]!;
    b[i] = b[i]! - w * c[i - 1]!;
    r[i] = r[i]! - w * r[i - 1]!;
  }
  const m = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) m[i] = (r[i]! - c[i]! * (m[i + 1] ?? 0)) / b[i]!;
  return { h, m };
}

function naturalAt(
  points: readonly UVPoint[],
  h: readonly number[],
  m: readonly number[],
  i: number,
  t: number
): UVPoint {
  const a = points[i]!;
  const b = points[i + 1]!;
  const span = h[i]!;
  const s = t * span;
  const ma = m[i]!;
  const mb = m[i + 1]!;
  const v =
    (ma * (span - s) ** 3 + mb * s ** 3) / (6 * span) +
    (a.v - (ma * span * span) / 6) * ((span - s) / span) +
    (b.v - (mb * span * span) / 6) * (s / span);
  return { u: a.u + s, v };
}

function naturalPoints(points: readonly UVPoint[]): UVPoint[] {
  if (!strictlyOrdered(points)) return [...points];
  const { h, m } = naturalMoments(points);
  return sample(points, (pts, i, t) => naturalAt(pts, h, m, i, t));
}

/** Centripetal Catmull-Rom (alpha 0.5) through the points, by the Barry-Goldman recursion. */
function catmullAt(points: readonly UVPoint[], i: number, t: number): UVPoint {
  const p1 = points[i]!;
  const p2 = points[i + 1]!;
  const p0 = i > 0 ? points[i - 1]! : { u: 2 * p1.u - p2.u, v: 2 * p1.v - p2.v };
  const p3 = i + 2 < points.length ? points[i + 2]! : { u: 2 * p2.u - p1.u, v: 2 * p2.v - p1.v };
  const d01 = Math.hypot(p1.u - p0.u, p1.v - p0.v);
  const d12 = Math.hypot(p2.u - p1.u, p2.v - p1.v);
  const d23 = Math.hypot(p3.u - p2.u, p3.v - p2.v);
  if (d01 === 0 || d12 === 0 || d23 === 0) return t < 1 ? p1 : p2;
  const t0 = 0;
  const t1 = Math.sqrt(d01);
  const t2 = t1 + Math.sqrt(d12);
  const t3 = t2 + Math.sqrt(d23);
  const at = t1 + t * (t2 - t1);
  const mix = (a: UVPoint, b: UVPoint, ra: number, rb: number): UVPoint => {
    const k = (at - ra) / (rb - ra);
    return { u: a.u + (b.u - a.u) * k, v: a.v + (b.v - a.v) * k };
  };
  const a1 = mix(p0, p1, t0, t1);
  const a2 = mix(p1, p2, t1, t2);
  const a3 = mix(p2, p3, t2, t3);
  const b1 = mix(a1, a2, t0, t2);
  const b2 = mix(a2, a3, t1, t3);
  return mix(b1, b2, t1, t2);
}

/** Clamped uniform cubic B-spline with repeated ends, evaluated by de Boor's algorithm. */
function basisPoints(points: readonly UVPoint[]): UVPoint[] {
  const n = points.length;
  const degree = Math.min(3, n - 1);
  const knots: number[] = [];
  for (let i = 0; i < n + degree + 1; i++) {
    if (i <= degree) knots.push(0);
    else if (i >= n) knots.push(1);
    else knots.push((i - degree) / (n - degree));
  }
  const at = (k: number, u: number): UVPoint => deBoor(points, knots, degree, k, u);
  const out: UVPoint[] = [at(degree, 0)];
  for (let k = degree; k < n; k++) {
    for (let s = 1; s <= SAMPLES; s++) {
      out.push(at(k, knots[k]! + (knots[k + 1]! - knots[k]!) * (s / SAMPLES)));
    }
  }
  return out;
}

function deBoor(
  control: readonly UVPoint[],
  knots: readonly number[],
  p: number,
  k: number,
  u: number
): UVPoint {
  const d: UVPoint[] = [];
  for (let j = 0; j <= p; j++) d.push(control[k - p + j]!);
  for (let r = 1; r <= p; r++) {
    for (let j = p; j >= r; j--) {
      const denom = knots[j + 1 + k - r]! - knots[j + k - p]!;
      const alpha = denom === 0 ? 0 : (u - knots[j + k - p]!) / denom;
      const prev = d[j - 1]!;
      const cur = d[j]!;
      d[j] = { u: prev.u + (cur.u - prev.u) * alpha, v: prev.v + (cur.v - prev.v) * alpha };
    }
  }
  return d[p]!;
}
