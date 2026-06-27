export type Vec3Tuple = [number, number, number];
export type QuatTuple = [number, number, number, number];
export type Mat4Tuple = [
  number, number, number, number,
  number, number, number, number,
  number, number, number, number,
  number, number, number, number
];

export type SplatFormat = "ply" | "spz" | "splat" | "ksplat" | "sog" | "rad" | "zip";
export type UpAxis = "y" | "z";
export type PlantOrganKind = "stem" | "branch" | "leaf" | "flower" | "fruit" | "root" | "custom";
export type RegionShapeType = "ellipsoid" | "box" | "capsule" | "cylinder";
export type RenderBackendName = "spark" | "webgpu-experimental" | "custom";

export interface PlantAssetTransform {
  /** Local object translation applied to both splats and organ debug/edit regions. */
  position?: Vec3Tuple;
  /** Euler rotation in degrees, order XYZ. Useful for fixing upside-down or z-up PLY assets. */
  rotationDeg?: Vec3Tuple;
  /** Uniform scale or XYZ scale. Negative values can be used for quick mirroring during debugging. */
  scale?: number | Vec3Tuple;
}

export interface PlantAssetSource {
  splatsUri: string;
  format?: SplatFormat;
  previewImageUri?: string;
  /** Display transform for the splat object. Organ regions are children of the splat object, so they follow this transform. */
  transform?: PlantAssetTransform;
}

export interface PlantBounds {
  min: Vec3Tuple;
  max: Vec3Tuple;
}

export interface OrganBounds {
  type: RegionShapeType;
  center: Vec3Tuple;
  size: Vec3Tuple;
  rotation?: QuatTuple;
  softness?: number;
}

export interface OrganMotionParams {
  amplitude: number;
  frequency: number;
  phase: number;
  stiffness: number;
  direction?: Vec3Tuple;
  tipGain?: number;
  turbulence?: number;
  wiltDrop?: number;
  growthReveal?: number;
}

export interface PlantMotionParams {
  /** leaf only: 0=root, 1=tip default center for region */
  leafU?: number;
  /** leaf only: broad leaves flutter more around this v axis */
  leafV?: number;
  /** stem/branch only: 0=base, 1=end */
  axisS?: number;
  /** tissue stiffness multiplier; 1 = normal */
  stiffness?: number;
}

export interface PlantOrgan {
  id: number;
  parentId: number | null;
  kind: PlantOrganKind;
  name: string;
  bounds: OrganBounds;
  motion: OrganMotionParams;
  plant?: PlantMotionParams;
  metadata?: Record<string, unknown>;
}

export interface WindPreset {
  direction: Vec3Tuple;
  strength: number;
  gust: number;
  frequency: number;
  turbulence?: number;
}

export interface PlantPresets {
  wind: WindPreset;
  hydration?: {
    defaultValue: number;
    wiltStrength?: number;
  };
  growth?: {
    defaultValue: number;
  };
}

export interface PlantRenderOptions {
  backend: RenderBackendName;
  lod?: boolean | number;
  lodScale?: number;
  maxSh?: number;
  opacity?: number;
  debugRegions?: boolean;
  /** cpu-bindings uses per-Gaussian plant coordinates; regions uses SDF organ regions. */
  motionBackend?: "cpu-bindings" | "regions";
  /** Target CPU deformation update rate. Rendering continues at the display frame rate. */
  motionHz?: number;
}


export interface PlantBindingsSource {
  uri: string;
  format: "npz" | "bin" | "json";
  fields?: string[];
}

export interface PlantAssetManifest {
  version: string;
  name: string;
  source: PlantAssetSource;
  units: "meters" | "centimeters" | "millimeters" | "unknown";
  upAxis: UpAxis;
  bounds?: PlantBounds;
  organs: PlantOrgan[];
  /** Optional precomputed per-Gaussian bindings produced by the preprocessing pipeline. */
  bindings?: PlantBindingsSource;
  presets: PlantPresets;
  render: PlantRenderOptions;
  metadata?: Record<string, unknown>;
}

export interface SplatBinding {
  splatIndex: number;
  organId: number;
  /** leaf: [u, v, normalOffset], stem: [s, radialDistance, theta] */
  local: Vec3Tuple;
  stiffness: number;
  phase: number;
  weights?: [number, number, number, number];
}

export interface PackedSplatBindings {
  organIds: Uint32Array;
  local: Float32Array;
  stiffness: Float32Array;
  phase: Float32Array;
  count: number;
}

export interface WindSample {
  displacement: Vec3Tuple;
  bend: number;
  flutter: number;
}
