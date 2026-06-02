export interface Sample {
  inputs: number[];
  label: number;
}

const XOR: Sample[] = [
  { inputs: [0, 0], label: 0 },
  { inputs: [0, 1], label: 1 },
  { inputs: [1, 0], label: 1 },
  { inputs: [1, 1], label: 0 },
];

export function generateDataset(inputSize: number, numSamples = 8): Sample[] {
  if (inputSize === 2) return XOR;

  return Array.from({ length: numSamples }, () => ({
    inputs: Array.from({ length: inputSize }, () => Math.round(Math.random())),
    label: Math.round(Math.random()),
  }));
}
