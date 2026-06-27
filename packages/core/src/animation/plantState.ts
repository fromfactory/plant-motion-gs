import type { Vec3Tuple } from "../types";

export interface ContactImpulse {
  organId: number;
  strength: number;
  direction: Vec3Tuple;
  time: number;
  duration: number;
}

export interface PlantSimulationState {
  time: number;
  deltaTime: number;
  hydration: number;
  growth: number;
  windStrength: number;
  impulses: ContactImpulse[];
}

export function createDefaultPlantState(): PlantSimulationState {
  return {
    time: 0,
    deltaTime: 0,
    hydration: 1,
    growth: 1,
    windStrength: 1,
    impulses: []
  };
}

export function stepPlantState(state: PlantSimulationState, time: number): PlantSimulationState {
  const deltaTime = Math.max(0, time - state.time);
  const impulses = state.impulses.filter((impulse) => time - impulse.time < impulse.duration);
  return { ...state, time, deltaTime, impulses };
}
