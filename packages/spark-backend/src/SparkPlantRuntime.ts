import * as THREE from "three";
import {
  createDefaultPlantState,
  evaluateOrganDeformation,
  loadBindingsBinary,
  OrganGraph,
  resolveAssetUri,
  stepPlantState,
  WindField,
  type BrowserSplatBindings,
  type PlantAssetManifest,
  type PlantOrgan,
  type PlantSimulationState,
  type Vec3Tuple
} from "@plant-motion-gs/core";
import {
  SplatEdit,
  SplatEditRgbaBlendMode,
  SplatEditSdf,
  SplatEditSdfType,
  SplatMesh
} from "@sparkjsdev/spark";

export interface SparkOrganEdit {
  organId: number;
  edit: SplatEdit;
  sdf: SplatEditSdf;
}

export interface SparkPlantRuntimeOptions {
  scene: THREE.Scene;
  manifestUrl: string;
  asset: PlantAssetManifest;
}

type MotionBackend = "cpu-bindings" | "regions";

type OrganMotionState = {
  root: THREE.Vector3;
  tip: THREE.Vector3;
};

type BaseSplats = {
  count: number;
  centers: Float32Array;
  scales: Float32Array;
  quaternions: Float32Array;
  opacity: Float32Array;
  colors: Float32Array;
  fallbackS: Float32Array;
};

function applySourceTransform(object: THREE.Object3D, transform: PlantAssetManifest["source"]["transform"]): void {
  if (!transform) return;
  if (transform.position) object.position.fromArray(transform.position);
  if (transform.rotationDeg) {
    object.rotation.set(
      THREE.MathUtils.degToRad(transform.rotationDeg[0]),
      THREE.MathUtils.degToRad(transform.rotationDeg[1]),
      THREE.MathUtils.degToRad(transform.rotationDeg[2]),
      "XYZ"
    );
  }
  if (typeof transform.scale === "number") object.scale.setScalar(transform.scale);
  else if (transform.scale) object.scale.fromArray(transform.scale);
}

function cacheBusted(url: string): string {
  const out = new URL(url, window.location.href);
  out.searchParams.set("_asset", Date.now().toString());
  return out.toString();
}

const SHAPE_MAP: Record<string, SplatEditSdfType> = {
  ellipsoid: SplatEditSdfType.ELLIPSOID,
  box: SplatEditSdfType.BOX,
  capsule: SplatEditSdfType.CAPSULE,
  cylinder: SplatEditSdfType.CYLINDER
};

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function smooth01(value: number): number {
  const x = clamp01(value);
  return x * x * (3 - 2 * x);
}

function metadataNumber(organ: PlantOrgan, key: string, fallback: number): number {
  const value = organ.metadata?.[key];
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function tupleVector(value: Vec3Tuple): THREE.Vector3 {
  return new THREE.Vector3(value[0], value[1], value[2]);
}

export class SparkPlantRuntime {
  readonly scene: THREE.Scene;
  readonly manifestUrl: string;
  readonly asset: PlantAssetManifest;
  readonly graph: OrganGraph;
  readonly wind: WindField;
  readonly root = new THREE.Group();
  state: PlantSimulationState;
  splats: SplatMesh | null = null;
  edits: SparkOrganEdit[] = [];
  debugObjects: THREE.Object3D[] = [];

  private backend: MotionBackend;
  private bindings: BrowserSplatBindings | null = null;
  private baseSplats: BaseSplats | null = null;
  private lastCpuUpdate = Number.NEGATIVE_INFINITY;
  private motionHz: number;
  private debugVisible = true;
  private localDown = new THREE.Vector3(0, -1, 0);
  private localUp = new THREE.Vector3(0, 1, 0);
  private plantScale = 1;
  private assignedBindings = 0;
  private readonly organDirections = new Map<number, THREE.Vector3>();
  private readonly organSides = new Map<number, THREE.Vector3>();

  constructor(options: SparkPlantRuntimeOptions) {
    this.scene = options.scene;
    this.manifestUrl = options.manifestUrl;
    this.asset = options.asset;
    this.graph = OrganGraph.fromAsset(options.asset);
    this.wind = new WindField({ preset: options.asset.presets.wind, upAxis: options.asset.upAxis });
    this.state = createDefaultPlantState();
    this.state.hydration = options.asset.presets.hydration?.defaultValue ?? 1;
    this.state.growth = options.asset.presets.growth?.defaultValue ?? 1;
    this.backend = options.asset.render.motionBackend ?? (options.asset.bindings?.format === "bin" ? "cpu-bindings" : "regions");
    this.motionHz = Math.max(1, options.asset.render.motionHz ?? 15);
    applySourceTransform(this.root, options.asset.source.transform);
    this.root.name = "plant-motion-gs-root";
    this.scene.add(this.root);
  }

  get motionBackend(): MotionBackend {
    return this.backend;
  }

  get bindingCount(): number {
    return this.bindings?.count ?? 0;
  }

  get assignedBindingCount(): number {
    return this.assignedBindings;
  }

  async load(): Promise<SplatMesh> {
    const sourceUrl = cacheBusted(resolveAssetUri(this.manifestUrl, this.asset.source.splatsUri));
    const useCpu = this.backend === "cpu-bindings" && this.asset.bindings?.format === "bin";
    const splats = new SplatMesh({
      url: sourceUrl,
      editable: true,
      // Stable PLY order is required by the binding table.
      lod: useCpu ? false : (this.asset.render.lod ? "quality" : false),
      lodScale: this.asset.render.lodScale ?? 1,
      onLoad: (mesh: SplatMesh) => {
        const box = mesh.getBoundingBox(true);
        console.info("Plant splat local bbox", box.min, box.max);
      }
    });
    splats.opacity = this.asset.render.opacity ?? 1;
    this.root.add(splats);
    this.splats = splats;
    await splats.initialized;
    this.root.updateMatrixWorld(true);
    this.updateLocalAxes();
    this.attachDebugRegions();

    if (useCpu) {
      try {
        const bindingUrl = resolveAssetUri(this.manifestUrl, this.asset.bindings!.uri);
        this.bindings = await loadBindingsBinary(bindingUrl);
        this.assignedBindings = 0;
        for (let i = 0; i < this.bindings.count; i += 1) {
          if (this.bindings.organIds[i]! !== 0xffffffff) this.assignedBindings += 1;
        }
        this.cacheBaseSplats();
        console.info(`Per-Gaussian motion ready: ${this.baseSplats?.count ?? 0} splats, ${this.bindings.count} bindings, ${this.assignedBindings} assigned`);
      } catch (error) {
        console.error("Failed to initialize per-Gaussian motion; using region fallback", error);
        this.backend = "regions";
        this.attachOrganSdfEdits();
      }
    } else {
      this.backend = "regions";
      this.attachOrganSdfEdits();
    }
    return splats;
  }

  private updateLocalAxes(): void {
    const worldUp = this.asset.upAxis === "y" ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(0, 0, 1);
    const q = new THREE.Quaternion();
    this.root.getWorldQuaternion(q);
    q.invert();
    this.localUp.copy(worldUp).applyQuaternion(q).normalize();
    this.localDown.copy(this.localUp).multiplyScalar(-1);
    this.organDirections.clear();
    this.organSides.clear();
    for (const organ of this.asset.organs) {
      const direction = tupleVector(organ.motion.direction ?? this.asset.presets.wind.direction).normalize();
      this.organDirections.set(organ.id, direction);
      const side = new THREE.Vector3().crossVectors(direction, this.localUp);
      if (side.lengthSq() < 1e-8) side.set(0, 0, 1);
      this.organSides.set(organ.id, side.normalize());
    }
  }

  private cacheBaseSplats(): void {
    if (!this.splats?.packedSplats) throw new Error("Spark did not expose editable packedSplats");
    const count = this.splats.packedSplats.numSplats;
    const centers = new Float32Array(count * 3);
    const scales = new Float32Array(count * 3);
    const quaternions = new Float32Array(count * 4);
    const opacity = new Float32Array(count);
    const colors = new Float32Array(count * 3);
    const fallbackS = new Float32Array(count);
    const world = new THREE.Vector3();
    let minUp = Number.POSITIVE_INFINITY;
    let maxUp = Number.NEGATIVE_INFINITY;
    this.root.updateMatrixWorld(true);
    this.splats.forEachSplat((index, center, scale, quaternion, alpha, color) => {
      centers.set([center.x, center.y, center.z], index * 3);
      scales.set([scale.x, scale.y, scale.z], index * 3);
      quaternions.set([quaternion.x, quaternion.y, quaternion.z, quaternion.w], index * 4);
      opacity[index] = alpha;
      colors.set([color.r, color.g, color.b], index * 3);
      world.copy(center).applyMatrix4(this.root.matrixWorld);
      const up = this.asset.upAxis === "y" ? world.y : world.z;
      fallbackS[index] = up;
      minUp = Math.min(minUp, up);
      maxUp = Math.max(maxUp, up);
    });
    const height = Math.max(maxUp - minUp, 1e-6);
    for (let i = 0; i < count; i += 1) fallbackS[i] = clamp01((fallbackS[i]! - minUp) / height);
    const localBox = this.splats.getBoundingBox(true);
    this.plantScale = Math.max(localBox.getSize(new THREE.Vector3()).length(), 1e-6);
    this.baseSplats = { count, centers, scales, quaternions, opacity, colors, fallbackS };
  }

  private attachDebugRegions(): void {
    this.clearDebugRegions();
    if (!this.root) return;
    for (const organ of this.asset.organs) {
      const debug = new THREE.Mesh(
        new THREE.SphereGeometry(1, 16, 8),
        new THREE.MeshBasicMaterial({ wireframe: true, transparent: true, opacity: organ.kind === "leaf" ? 0.20 : 0.13 })
      );
      debug.name = `debug:${organ.name}`;
      debug.position.fromArray(organ.bounds.center);
      if (organ.bounds.rotation) debug.quaternion.fromArray(organ.bounds.rotation);
      debug.scale.fromArray(organ.bounds.size);
      debug.visible = this.debugVisible && (this.asset.render.debugRegions ?? true);
      this.root.add(debug);
      this.debugObjects.push(debug);
    }
  }

  private clearDebugRegions(): void {
    for (const object of this.debugObjects) {
      object.removeFromParent();
      if (object instanceof THREE.Mesh) {
        object.geometry.dispose();
        if (Array.isArray(object.material)) object.material.forEach((m) => m.dispose());
        else object.material.dispose();
      }
    }
    this.debugObjects = [];
  }

  attachOrganSdfEdits(): void {
    if (!this.splats) throw new Error("Call load() before attachOrganSdfEdits()");
    this.clearEdits();
    for (const organ of this.asset.organs) {
      const edit = new SplatEdit({
        name: `organ:${organ.name}`,
        rgbaBlendMode: SplatEditRgbaBlendMode.MULTIPLY,
        softEdge: organ.bounds.softness ?? 0.02,
        sdfSmooth: organ.bounds.softness ?? 0.02
      });
      const sdf = new SplatEditSdf({
        type: SHAPE_MAP[organ.bounds.type] ?? SplatEditSdfType.ELLIPSOID,
        opacity: 1,
        color: new THREE.Color(1, 1, 1),
        displace: new THREE.Vector3()
      });
      edit.position.fromArray(organ.bounds.center);
      if (organ.bounds.rotation) edit.quaternion.fromArray(organ.bounds.rotation);
      sdf.scale.fromArray(organ.bounds.size);
      edit.add(sdf);
      this.splats.add(edit);
      this.edits.push({ organId: organ.id, edit, sdf });
    }
  }

  clearEdits(): void {
    for (const item of this.edits) item.edit.removeFromParent();
    this.edits = [];
  }

  setWindStrength(value: number): void {
    this.state.windStrength = Math.max(0, value);
  }

  setHydration(value: number): void {
    this.state.hydration = clamp01(value);
  }

  setGrowth(value: number): void {
    this.state.growth = clamp01(value);
  }

  setMotionHz(value: number): void {
    this.motionHz = Math.max(1, value);
  }

  setDebugRegions(visible: boolean): void {
    this.debugVisible = visible;
    for (const object of this.debugObjects) object.visible = visible;
  }

  getWorldBoundingBox(): THREE.Box3 | null {
    if (!this.splats) return null;
    this.root.updateMatrixWorld(true);
    return this.splats.getBoundingBox(true).clone().applyMatrix4(this.root.matrixWorld);
  }

  private organStates(time: number): Map<number, OrganMotionState> {
    const states = new Map<number, OrganMotionState>();
    const dehydration = 1 - this.state.hydration;
    const globalDirection = tupleVector(this.asset.presets.wind.direction).normalize();
    const stemWave = Math.sin(time * 0.72) + 0.26 * Math.sin(time * 1.31 + 0.8);

    const compute = (organ: PlantOrgan): OrganMotionState => {
      const existing = states.get(organ.id);
      if (existing) return existing;
      const parent = organ.parentId === null ? null : compute(this.graph.get(organ.parentId));
      const root = parent?.tip.clone() ?? new THREE.Vector3();
      const tip = root.clone();
      const direction = this.organDirections.get(organ.id) ?? tupleVector(organ.motion.direction ?? this.asset.presets.wind.direction).normalize();
      const stiffness = Math.max(0.25, organ.motion.stiffness * (organ.plant?.stiffness ?? 1));
      const amplitude = organ.motion.amplitude * this.state.windStrength / stiffness;
      const frequency = Math.max(0.05, organ.motion.frequency * this.asset.presets.wind.frequency);
      const phase = organ.motion.phase;
      const wave = Math.sin(time * frequency + phase) + 0.22 * Math.sin(time * frequency * 2.17 + phase * 0.61);

      if (organ.kind === "stem") {
        const s0 = metadataNumber(organ, "axisStart", Math.max(0, (organ.plant?.axisS ?? 0.5) - 0.04));
        const s1 = metadataNumber(organ, "axisEnd", Math.min(1, (organ.plant?.axisS ?? 0.5) + 0.04));
        root.copy(globalDirection).multiplyScalar(amplitude * Math.pow(clamp01(s0), 1.7) * stemWave);
        tip.copy(globalDirection).multiplyScalar(amplitude * Math.pow(clamp01(s1), 1.7) * stemWave);
      } else if (organ.kind === "branch") {
        tip.addScaledVector(direction, amplitude * 0.72 * wave);
        tip.addScaledVector(this.localDown, dehydration * (organ.motion.wiltDrop ?? 0) * 0.72);
      } else if (organ.kind === "leaf") {
        tip.addScaledVector(direction, amplitude * wave);
        tip.addScaledVector(this.localDown, dehydration * (organ.motion.wiltDrop ?? 0));
      } else {
        tip.addScaledVector(direction, amplitude * 0.45 * wave);
      }
      const state = { root, tip };
      states.set(organ.id, state);
      return state;
    };
    for (const organ of this.asset.organs) compute(organ);
    return states;
  }

  private updateCpuMotion(time: number): void {
    if (!this.splats?.packedSplats || !this.baseSplats || !this.bindings) return;
    const packed = this.splats.packedSplats;
    const base = this.baseSplats;
    const binding = this.bindings;
    const count = Math.min(base.count, binding.count);
    const states = this.organStates(time);
    const dehydration = 1 - this.state.hydration;
    const fallbackDirection = tupleVector(this.asset.presets.wind.direction).normalize();
    const fallbackWave = Math.sin(time * 0.72) + 0.2 * Math.sin(time * 1.37 + 0.5);

    const center = new THREE.Vector3();
    const scale = new THREE.Vector3();
    const quaternion = new THREE.Quaternion();
    const color = new THREE.Color();
    const displacement = new THREE.Vector3();

    for (let i = 0; i < base.count; i += 1) {
      const ci = i * 3;
      const qi = i * 4;
      center.set(base.centers[ci]!, base.centers[ci + 1]!, base.centers[ci + 2]!);
      displacement.set(0, 0, 0);
      if (i < count) {
        const encoded = binding.organIds[i]!;
        const organId = encoded === 0xffffffff ? -1 : encoded;
        const organ = organId >= 0 ? this.graph.byId.get(organId) : undefined;
        const state = organ ? states.get(organ.id) : undefined;
        if (organ && state) {
          const rawU = binding.local[ci]!;
          let u = smooth01(rawU);
          if (organ.kind === "stem") {
            const start = metadataNumber(organ, "axisStart", Math.max(0, (organ.plant?.axisS ?? 0.5) - 0.05));
            const end = metadataNumber(organ, "axisEnd", Math.min(1, (organ.plant?.axisS ?? 0.5) + 0.05));
            u = smooth01((rawU - start) / Math.max(end - start, 1e-6));
          }
          displacement.lerpVectors(state.root, state.tip, u);
          if (organ.kind === "leaf") {
            const v = binding.local[ci + 1]!;
            const stiffness = Math.max(0.25, binding.stiffness[i]!);
            const frequency = Math.max(0.1, organ.motion.frequency * this.asset.presets.wind.frequency);
            const bindingPhase = binding.phase[i]!;
            const flutterWave = Math.sin(time * frequency * 3.05 + bindingPhase)
              + 0.38 * Math.sin(time * frequency * 5.11 + bindingPhase * 0.63);
            const direction = this.organDirections.get(organ.id)!;
            const side = this.organSides.get(organ.id)!;
            const edge = 0.35 + 0.65 * Math.min(1, Math.abs(v));
            const flutterAmp = organ.motion.amplitude * 0.48 * this.state.windStrength
              * Math.pow(clamp01(binding.local[ci]!), 1.7) * edge / stiffness;
            displacement.addScaledVector(side, flutterAmp * flutterWave);
            // A small curl component makes dehydration read as leaf-tip wilting, not whole-plant sinking.
            displacement.addScaledVector(direction, -dehydration * (organ.motion.wiltDrop ?? 0) * 0.12 * u * u);
          }
        } else {
          const s = base.fallbackS[i]!;
          displacement.copy(fallbackDirection).multiplyScalar(this.plantScale * 0.0045 * this.state.windStrength * s * s * fallbackWave);
        }
      }
      center.add(displacement);
      scale.set(base.scales[ci]!, base.scales[ci + 1]!, base.scales[ci + 2]!);
      quaternion.set(base.quaternions[qi]!, base.quaternions[qi + 1]!, base.quaternions[qi + 2]!, base.quaternions[qi + 3]!);
      color.setRGB(base.colors[ci]!, base.colors[ci + 1]!, base.colors[ci + 2]!);
      packed.setSplat(i, center, scale, quaternion, base.opacity[i]!, color);
    }
    packed.needsUpdate = true;
  }

  private updateRegionFallback(): void {
    const displacements = new Map<number, THREE.Vector3>();
    for (const organ of this.asset.organs) {
      const deformation = evaluateOrganDeformation(organ, this.wind, this.state);
      const own = tupleVector(deformation.displacement);
      if (organ.parentId !== null) own.add(displacements.get(organ.parentId) ?? new THREE.Vector3());
      displacements.set(organ.id, own);
    }
    for (const item of this.edits) item.sdf.displace.copy(displacements.get(item.organId) ?? new THREE.Vector3());
  }

  update(timeSeconds: number): void {
    this.state = stepPlantState(this.state, timeSeconds);
    if (this.backend === "cpu-bindings") {
      if (timeSeconds - this.lastCpuUpdate >= 1 / this.motionHz) {
        this.updateCpuMotion(timeSeconds);
        this.lastCpuUpdate = timeSeconds;
      }
    } else {
      this.updateRegionFallback();
    }
  }

  dispose(): void {
    this.clearEdits();
    this.clearDebugRegions();
    this.splats?.dispose();
    this.root.removeFromParent();
  }
}
