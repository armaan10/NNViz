// SGD weight update for one layer.
// Thread j updates all weights feeding into output neuron j, plus bias j.
// W[i][j] -= lr * a[i] * δ[j]
// b[j]    -= lr * δ[j]

struct UpdateParams {
  in_size:       u32,   // fan-in  (a_{l-1} size)
  out_size:      u32,   // fan-out (δ_l size)
  weight_offset: u32,   // offset into weights for this layer
  bias_offset:   u32,   // offset into biases  for this layer
  in_act_offset: u32,   // offset into activations for a_{l-1}
  delta_offset:  u32,   // offset into deltas for δ_l
  _pad1:         u32,
  _pad2:         u32,
};
struct TrainParams { label: f32, lr: f32, _p1: f32, _p2: f32 };

@group(0) @binding(0) var<storage, read_write> weights:     array<f32>;
@group(0) @binding(1) var<storage, read_write> biases:      array<f32>;
@group(0) @binding(2) var<storage, read>       activations: array<f32>;
@group(0) @binding(3) var<storage, read>       deltas:      array<f32>;
@group(0) @binding(4) var<uniform>             params:      UpdateParams;
@group(0) @binding(5) var<uniform>             train:       TrainParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let j = id.x;
  if (j >= params.out_size) { return; }

  let delta_j = deltas[params.delta_offset + j];
  let lr      = train.lr;

  for (var i = 0u; i < params.in_size; i++) {
    weights[params.weight_offset + i * params.out_size + j] -=
      lr * activations[params.in_act_offset + i] * delta_j;
  }
  biases[params.bias_offset + j] -= lr * delta_j;
}
