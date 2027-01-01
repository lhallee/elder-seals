/**
 * Public barrel export for Elder Seals zero-dependency in-browser AI Coach & Bot inference
 * (V1 ResMLP fallback + V2 CPU Student + opt-in WebGPU Flagship).
 */

export * from './featurizer';
export * from './inference';
export * from './featurizerV2';
export * from './cpuStudentV2';
export * from './coachInference';
export type {
  FlagshipWebGpuLoadResult,
  LoadedFlagshipWebGpuModel,
  LoadFlagshipWebGpuOptions,
  NavigatorGpuLike,
  OrtInferenceSessionLike,
  OrtTensorData,
  OrtTensorLike,
  OrtTensorType,
  OrtWebRuntimeLike,
} from './flagshipWebGpu';
