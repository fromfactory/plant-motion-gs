import type { PlantOrgan, Vec3Tuple, WindPreset, WindSample } from "../types";
import { fbm1D } from "../math/noise";
import { clamp01, mul3, normalize3 } from "../math/vec3";
import type { PlantSimulationState } from "./plantState";

export interface WindFieldOptions {
  preset: WindPreset;
  upAxis?: "y" | "z";
}

type OrganMotionProfile = {
  windGain: number;
  flutterGain: number;
  hydrationGain: number;
  stiffnessBias: number;
};

function profileFor(organ: PlantOrgan): OrganMotionProfile {
  switch (organ.kind) {
    case "stem":
      // The main stem should read as a continuous low-frequency bend, not as a moving block.
      return { windGain: 0.22, flutterGain: 0.0, hydrationGain: 0.0, stiffnessBias: 1.35 };
    case "branch":
      // Branches/petioles follow the stem and droop moderately when dehydrated.
      return { windGain: 0.48, flutterGain: 0.08, hydrationGain: 0.38, stiffnessBias: 1.05 };
    case "leaf":
      // Leaves inherit their parent motion, then add local flutter and tip droop.
      return { windGain: 0.70, flutterGain: 0.58, hydrationGain: 1.0, stiffnessBias: 0.82 };
    case "flower":
    case "fruit":
      return { windGain: 0.36, flutterGain: 0.04, hydrationGain: 0.20, stiffnessBias: 1.25 };
    default:
      return { windGain: 0.35, flutterGain: 0.04, hydrationGain: 0.15, stiffnessBias: 1.0 };
  }
}

export class WindField {
  readonly preset: WindPreset;
  readonly upAxis: "y" | "z";

  constructor(options: WindFieldOptions) {
    this.preset = options.preset;
    this.upAxis = options.upAxis ?? "y";
  }

  sampleOrgan(organ: PlantOrgan, state: PlantSimulationState): WindSample {
    const p = this.preset;
    const profile = profileFor(organ);
    const direction = normalize3(organ.motion.direction ?? p.direction);
    const plantStiffness = organ.plant?.stiffness ?? 1;
    const stiffness = Math.max(0.001, organ.motion.stiffness * plantStiffness * profile.stiffnessBias);
    const frequency = Math.max(0.001, organ.motion.frequency * p.frequency);
    const amplitude = organ.motion.amplitude * p.strength * state.windStrength / stiffness;
    const phase = organ.motion.phase + organ.id * 0.173;
    const t = state.time;

    const tipGain = organ.motion.tipGain ?? organ.plant?.leafU ?? organ.plant?.axisS ?? 0.5;
    const tip = clamp01(tipGain);
    const rootToTipGain = organ.kind === "leaf" ? 0.18 + Math.pow(tip, 1.85) : 0.18 + Math.pow(tip, 1.35);

    // Stems receive only a slow low-frequency sway. Leaves receive a higher-frequency flutter term.
    const gust = 1 + p.gust * (fbm1D(t * 0.22 + organ.id * 0.17, 11) * 2 - 1);
    const slow = Math.sin(t * frequency + phase);
    const flutterBase = Math.sin(t * frequency * 2.73 + phase * 1.91) + 0.45 * Math.sin(t * frequency * 4.17 + phase * 0.63);
    const flutter = flutterBase * (organ.motion.turbulence ?? p.turbulence ?? 0.18) * profile.flutterGain;

    const scalar = amplitude * profile.windGain * rootToTipGain * gust * (slow + flutter);
    const displacement: Vec3Tuple = mul3(direction, scalar);

    // Hydration is not a whole-plant downward translation. The stem stays almost fixed;
    // branch tips and leaf tips droop more strongly, proportional to their root->tip coordinate.
    const wilt = organ.motion.wiltDrop ?? 0;
    const dehydration = Math.max(0, 1 - state.hydration);
    const hydrationDrop = dehydration * wilt * profile.hydrationGain * (0.25 + 0.75 * rootToTipGain);
    if (this.upAxis === "y") displacement[1] -= hydrationDrop;
    else displacement[2] -= hydrationDrop;

    return {
      displacement,
      bend: scalar,
      flutter
    };
  }
}
