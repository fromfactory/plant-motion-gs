/** Deterministic tiny value noise. Good enough for wind variation and stable per-organ phases. */
export function hash01(n: number): number {
  const x = Math.sin(n * 127.1 + 311.7) * 43758.5453123;
  return x - Math.floor(x);
}

export function smoothstep(t: number): number {
  return t * t * (3 - 2 * t);
}

export function valueNoise1D(x: number, seed = 0): number {
  const i = Math.floor(x);
  const f = x - i;
  const a = hash01(i + seed * 101.3);
  const b = hash01(i + 1 + seed * 101.3);
  return a + (b - a) * smoothstep(f);
}

export function fbm1D(x: number, seed = 0, octaves = 3): number {
  let amp = 0.5;
  let freq = 1;
  let sum = 0;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    sum += amp * valueNoise1D(x * freq, seed + i * 13.37);
    norm += amp;
    amp *= 0.5;
    freq *= 2.03;
  }
  return norm > 0 ? sum / norm : 0;
}
