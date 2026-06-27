import type { PlantAssetManifest, PlantOrgan } from "../types";

export class OrganGraph {
  readonly organs: PlantOrgan[];
  readonly byId: Map<number, PlantOrgan>;
  readonly children: Map<number, PlantOrgan[]>;

  constructor(organs: PlantOrgan[]) {
    this.organs = [...organs].sort((a, b) => a.id - b.id);
    this.byId = new Map(this.organs.map((organ) => [organ.id, organ]));
    this.children = new Map();

    for (const organ of this.organs) {
      if (organ.parentId == null) continue;
      const list = this.children.get(organ.parentId) ?? [];
      list.push(organ);
      this.children.set(organ.parentId, list);
    }
  }

  static fromAsset(asset: PlantAssetManifest): OrganGraph {
    return new OrganGraph(asset.organs);
  }

  get(id: number): PlantOrgan {
    const organ = this.byId.get(id);
    if (!organ) throw new Error(`Unknown organ id: ${id}`);
    return organ;
  }

  roots(): PlantOrgan[] {
    return this.organs.filter((organ) => organ.parentId == null);
  }

  descendants(id: number): PlantOrgan[] {
    const out: PlantOrgan[] = [];
    const stack = [...(this.children.get(id) ?? [])];
    while (stack.length > 0) {
      const organ = stack.pop();
      if (!organ) continue;
      out.push(organ);
      stack.push(...(this.children.get(organ.id) ?? []));
    }
    return out;
  }
}
