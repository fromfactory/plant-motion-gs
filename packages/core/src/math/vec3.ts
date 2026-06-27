import type { Vec3Tuple } from "../types";

export function vec3(x = 0, y = 0, z = 0): Vec3Tuple {
  return [x, y, z];
}

export function add3(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function sub3(a: Vec3Tuple, b: Vec3Tuple): Vec3Tuple {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function mul3(a: Vec3Tuple, s: number): Vec3Tuple {
  return [a[0] * s, a[1] * s, a[2] * s];
}

export function dot3(a: Vec3Tuple, b: Vec3Tuple): number {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function length3(a: Vec3Tuple): number {
  return Math.sqrt(dot3(a, a));
}

export function normalize3(a: Vec3Tuple, fallback: Vec3Tuple = [1, 0, 0]): Vec3Tuple {
  const len = length3(a);
  if (len <= 1e-8) return [...fallback] as Vec3Tuple;
  return [a[0] / len, a[1] / len, a[2] / len];
}

export function lerp3(a: Vec3Tuple, b: Vec3Tuple, t: number): Vec3Tuple {
  return [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t
  ];
}

export function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

export function boundsCenter(min: Vec3Tuple, max: Vec3Tuple): Vec3Tuple {
  return [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5];
}

export function boundsSize(min: Vec3Tuple, max: Vec3Tuple): Vec3Tuple {
  return [Math.max(1e-5, max[0] - min[0]), Math.max(1e-5, max[1] - min[1]), Math.max(1e-5, max[2] - min[2])];
}
