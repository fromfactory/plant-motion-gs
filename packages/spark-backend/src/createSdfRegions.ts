import type { PlantAssetManifest, PlantOrgan, Vec3Tuple } from "@plant-motion-gs/core";

export interface LeafRegionInput {
  name: string;
  center: Vec3Tuple;
  size: Vec3Tuple;
  direction?: Vec3Tuple;
  parentId?: number | null;
  amplitude?: number;
  frequency?: number;
  phase?: number;
  stiffness?: number;
}

export function addLeafRegions(asset: PlantAssetManifest, leaves: LeafRegionInput[]): PlantAssetManifest {
  const maxId = asset.organs.reduce((m, organ) => Math.max(m, organ.id), -1);
  const newOrgans: PlantOrgan[] = leaves.map((leaf, i) => ({
    id: maxId + 1 + i,
    parentId: leaf.parentId ?? null,
    kind: "leaf",
    name: leaf.name,
    bounds: {
      type: "ellipsoid",
      center: leaf.center,
      size: leaf.size,
      softness: Math.min(...leaf.size) * 0.2
    },
    plant: {
      leafU: 0.75,
      stiffness: leaf.stiffness ?? 0.8
    },
    motion: {
      amplitude: leaf.amplitude ?? 0.03,
      frequency: leaf.frequency ?? 1.4,
      phase: leaf.phase ?? i * 1.619,
      stiffness: leaf.stiffness ?? 0.8,
      direction: leaf.direction ?? asset.presets.wind.direction,
      tipGain: 0.85,
      turbulence: 0.3,
      wiltDrop: 0.04
    }
  }));

  return { ...asset, organs: [...asset.organs, ...newOrgans] };
}
