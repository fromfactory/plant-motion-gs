import "./style.css";
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import GUI from "lil-gui";
import { SparkRenderer } from "@sparkjsdev/spark";
import { loadPlantAssetManifest } from "@plant-motion-gs/core";
import { SparkPlantRuntime } from "@plant-motion-gs/spark-backend";

const app = document.querySelector<HTMLDivElement>("#app");
if (!app) throw new Error("#app not found");

const info = document.createElement("div");
info.className = "info";
info.innerHTML = "<strong>Plant Motion GS</strong><br>Loading plant asset…";
app.appendChild(info);

const params = new URLSearchParams(location.search);
const assetParam = params.get("asset") ?? "/assets/plant.asset.json";
const manifestUrl = new URL(assetParam, window.location.href).toString();

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d0f12);

const camera = new THREE.PerspectiveCamera(60, window.innerWidth / window.innerHeight, 0.001, 1000);
camera.position.set(0, 1.1, 2.8);

const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
app.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0.6, 0);
controls.enableDamping = true;
controls.update();

const spark = new SparkRenderer({ renderer });
scene.add(spark);

const grid = new THREE.GridHelper(2, 20);
grid.position.y = 0;
scene.add(grid);

const gui = new GUI({ title: "Plant Motion GS" });
const sim = {
  windStrength: 1.25,
  hydration: 1.0,
  growth: 1.0,
  motionHz: 12,
  debugRegions: true,
  resetView: (): void => framePlant()
};
gui.add(sim, "windStrength", 0, 3, 0.01).name("wind");
gui.add(sim, "hydration", 0, 1, 0.01).name("hydration");
gui.add(sim, "growth", 0, 1, 0.01).name("growth");
gui.add(sim, "motionHz", 2, 30, 1).name("motion update Hz").onChange((value: number) => runtime?.setMotionHz(value));
gui.add(sim, "debugRegions").name("show organs").onChange((value: boolean) => runtime?.setDebugRegions(value));
gui.add(sim, "resetView").name("frame plant");

let runtime: SparkPlantRuntime | null = null;

function framePlant(): void {
  const box = runtime?.getWorldBoundingBox();
  if (!box || box.isEmpty()) return;
  const sphere = box.getBoundingSphere(new THREE.Sphere());
  const radius = Math.max(sphere.radius, 0.01);
  controls.target.copy(sphere.center);
  camera.position.copy(sphere.center).add(new THREE.Vector3(radius * 0.75, radius * 0.42, radius * 2.5));
  camera.near = Math.max(radius / 1000, 0.0001);
  camera.far = Math.max(radius * 30, 10);
  camera.updateProjectionMatrix();
  controls.update();
}

function formatTransform(rotation: [number, number, number] | undefined): string {
  return rotation ? `${rotation[0]}, ${rotation[1]}, ${rotation[2]}°` : "0, 0, 0°";
}

async function boot(): Promise<void> {
  const asset = await loadPlantAssetManifest(manifestUrl);
  asset.render.debugRegions = sim.debugRegions;
  runtime = new SparkPlantRuntime({ scene, manifestUrl, asset });
  await runtime.load();
  runtime.setMotionHz(sim.motionHz);
  runtime.setDebugRegions(sim.debugRegions);
  framePlant();

  const assigned = runtime.assignedBindingCount;
  const total = runtime.bindingCount;
  const coverage = total > 0 ? `${((assigned / total) * 100).toFixed(1)}%` : "region fallback";
  info.innerHTML = `
    <strong>${asset.name}</strong><br>
    Motion: <code>${runtime.motionBackend}</code><br>
    Bindings: <code>${assigned.toLocaleString()} / ${total.toLocaleString()} (${coverage})</code><br>
    Organs: <code>${asset.organs.length}</code><br>
    Applied rotation: <code>${formatTransform(asset.source.transform?.rotationDeg)}</code><br>
    <span class="hint">The rotation shown here is the transform actually applied to both splats and organ regions.</span>
  `;
}

boot().catch((err: unknown) => {
  console.error(err);
  info.innerHTML = `
    <strong>Failed to load Plant Motion GS asset.</strong><br>
    ${err instanceof Error ? err.message : String(err)}<br><br>
    Confirm that <code>plant.asset.json</code>, <code>plant.bindings.bin</code>, and <code>plant.ply</code> are in <code>public/assets</code>.
  `;
});

renderer.setAnimationLoop((timeMs) => {
  const timeSeconds = timeMs * 0.001;
  controls.update();
  if (runtime) {
    runtime.setWindStrength(sim.windStrength);
    runtime.setHydration(sim.hydration);
    runtime.setGrowth(sim.growth);
    runtime.update(timeSeconds);
  }
  renderer.render(scene, camera);
});

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
