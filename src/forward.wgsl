struct LayerParams {
  in_size:       u32,
  out_size:      u32,
  weight_offset: u32,
  bias_offset:   u32,
  in_offset:     u32,
  out_offset:    u32,
  is_output:     u32,
  _pad:          u32,
};

@group(0) @binding(0) var<storage, read>       weights:     array<f32>;
@group(0) @binding(1) var<storage, read>       biases:      array<f32>;
@group(0) @binding(2) var<storage, read_write> activations: array<f32>;
@group(0) @binding(3) var<uniform>             params:      LayerParams;

fn relu(x: f32) -> f32    { return max(0.0, x); }
fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let j = id.x;
  if (j >= params.out_size) { return; }

  // dot product: row i of input × column j of weight matrix
  // weights are stored row-major: W[i][j] = weights[weight_offset + i * out_size + j]
  var sum = biases[params.bias_offset + j];
  for (var i = 0u; i < params.in_size; i++) {
    sum += activations[params.in_offset + i]
         * weights[params.weight_offset + i * params.out_size + j];
  }

  activations[params.out_offset + j] = select(relu(sum), sigmoid(sum), params.is_output == 1u);
}
