// Computes layer deltas going backwards.
// Output layer: δ = ŷ - y  (BCE + sigmoid combined gradient, no separate chain rule needed)
// Hidden layer: δ_j = (Σ_k W_next[j][k] * δ_next[k]) * ReLU'(a_j)

struct DeltaParams {
  cur_size:           u32,   // neurons in this layer (size of δ we're computing)
  next_size:          u32,   // neurons in next layer  (size of δ_next); unused if output
  next_weight_offset: u32,   // offset into weights for the next layer's W
  cur_act_offset:     u32,   // offset into activations for a_l (this layer's output)
  cur_delta_offset:   u32,   // offset into deltas for δ_l (output of this shader)
  next_delta_offset:  u32,   // offset into deltas for δ_next; unused if output
  is_output:          u32,   // 1 → output layer, 0 → hidden
  _pad:               u32,
};
struct TrainParams { label: f32, lr: f32, _p1: f32, _p2: f32 };

@group(0) @binding(0) var<storage, read>       weights:     array<f32>;
@group(0) @binding(1) var<storage, read>       activations: array<f32>;
@group(0) @binding(2) var<storage, read_write> deltas:      array<f32>;
@group(0) @binding(3) var<uniform>             params:      DeltaParams;
@group(0) @binding(4) var<uniform>             train:       TrainParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let j = id.x;
  if (j >= params.cur_size) { return; }

  if (params.is_output == 1u) {
    deltas[params.cur_delta_offset + j] = activations[params.cur_act_offset + j] - train.label;
  } else {
    let act_j = activations[params.cur_act_offset + j];
    var grad   = 0.0;
    for (var k = 0u; k < params.next_size; k++) {
      // W_next is row-major [cur_size × next_size]: W[j][k] = weights[offset + j*next_size + k]
      grad += weights[params.next_weight_offset + j * params.next_size + k]
            * deltas[params.next_delta_offset + k];
    }
    deltas[params.cur_delta_offset + j] = grad * select(0.0, 1.0, act_j > 0.0);
  }
}
