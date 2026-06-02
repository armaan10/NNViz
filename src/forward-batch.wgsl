// Batched forward pass: one thread per (sample, output-neuron) pair.
// Activation buffer is section-major:
//   section for layer l's output starts at out_base = outOffset * batchSize.
//   Sample s, neuron j: activations[out_base + s * out_size + j]

struct BatchLayerParams {
  in_size:    u32,
  out_size:   u32,
  w_offset:   u32,
  b_offset:   u32,
  in_base:    u32,   // = inOffset  * batchSize  (precomputed on CPU)
  out_base:   u32,   // = outOffset * batchSize
  batch_size: u32,
  is_output:  u32,
};

@group(0) @binding(0) var<storage, read>       weights:     array<f32>;
@group(0) @binding(1) var<storage, read>       biases:      array<f32>;
@group(0) @binding(2) var<storage, read_write> activations: array<f32>;
@group(0) @binding(3) var<uniform>             params:      BatchLayerParams;

fn relu(x: f32) -> f32    { return max(0.0, x); }
fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let s = id.x; // sample index
  let j = id.y; // output neuron index
  if (s >= params.batch_size || j >= params.out_size) { return; }

  var sum = biases[params.b_offset + j];
  for (var i = 0u; i < params.in_size; i++) {
    sum += activations[params.in_base + s * params.in_size + i]
         * weights[params.w_offset + i * params.out_size + j];
  }

  activations[params.out_base + s * params.out_size + j] =
    select(relu(sum), sigmoid(sum), params.is_output == 1u);
}
