import type { PlantAssetManifest } from "../types";

export function validatePlantAssetManifest(asset: PlantAssetManifest): PlantAssetManifest {
  if (!asset.version) throw new Error("Plant asset requires version");
  if (!asset.name) throw new Error("Plant asset requires name");
  if (!asset.source?.splatsUri) throw new Error("Plant asset requires source.splatsUri");
  if (!Array.isArray(asset.organs)) throw new Error("Plant asset requires organs[]");
  const seen = new Set<number>();
  for (const organ of asset.organs) {
    if (seen.has(organ.id)) throw new Error(`Duplicate organ id: ${organ.id}`);
    seen.add(organ.id);
    if (!organ.name) throw new Error(`Organ ${organ.id} requires name`);
    if (!organ.bounds?.center || !organ.bounds?.size) throw new Error(`Organ ${organ.name} requires bounds`);
  }
  return asset;
}

export async function loadPlantAssetManifest(url: string): Promise<PlantAssetManifest> {
  const requestUrl = new URL(url, window.location.href);
  requestUrl.searchParams.set("_asset", Date.now().toString());
  const response = await fetch(requestUrl, { cache: "no-store" });
  if (!response.ok) throw new Error(`Failed to load plant asset ${url}: ${response.status}`);
  const json = await response.json() as PlantAssetManifest;
  return validatePlantAssetManifest(json);
}

export function resolveAssetUri(manifestUrl: string, uri: string): string {
  return new URL(uri, manifestUrl).toString();
}
