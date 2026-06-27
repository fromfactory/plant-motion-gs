import type { PlantOrgan, Vec3Tuple, WindSample } from "../types";
import type { PlantSimulationState } from "../animation/plantState";
import type { WindField } from "../animation/wind";

export interface OrganDeformation {
  organId: number;
  displacement: Vec3Tuple;
  bend: number;
  flutter: number;
  opacityScale: number;
  scale: Vec3Tuple;
}

export function evaluateOrganDeformation(
  organ: PlantOrgan,
  wind: WindField,
  state: PlantSimulationState
): OrganDeformation {
  const sample: WindSample = wind.sampleOrgan(organ, state);
  const growthReveal = organ.motion.growthReveal ?? 0;
  const scaleScalar = growthReveal > 0 ? Math.min(1, Math.max(0.001, state.growth / growthReveal)) : 1;
  const wiltOpacity = 1 - Math.max(0, 1 - state.hydration) * 0.18;

  return {
    organId: organ.id,
    displacement: sample.displacement,
    bend: sample.bend,
    flutter: sample.flutter,
    opacityScale: wiltOpacity,
    scale: [scaleScalar, scaleScalar, scaleScalar]
  };
}
