// Per-neuron mean and variance reduction across a batch.
// One thread per neuron j in the section.
// Uses Welford's online algorithm for numerical stability.

struct ReduceParams {
  section_base: u32,  // start of this layer's data in the batch activation buffer
  neuron_size:  u32,  // neurons in this section
  batch_size:   u32,  // number of samples
  mean_offset:  u32,  // where to write into meanBuf / varBuf
  _p1: u32, _p2: u32, _p3: u32, _p4: u32,
};

@group(0) @binding(0) var<storage, read>       activations: array<f32>;
@group(0) @binding(1) var<storage, read_write> meanBuf:     array<f32>;
@group(0) @binding(2) var<storage, read_write> varBuf:      array<f32>;
@group(0) @binding(3) var<uniform>             params:      ReduceParams;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let j = id.x;
  if (j >= params.neuron_size) { return; }

  var mean = 0.0;
  var M2   = 0.0;
  for (var s = 0u; s < params.batch_size; s++) {
    let x     = activations[params.section_base + s * params.neuron_size + j];
    let delta = x - mean;
    mean     += delta / f32(s + 1u);
    M2       += delta * (x - mean);
  }

  meanBuf[params.mean_offset + j] = mean;
  varBuf [params.mean_offset + j] = M2 / f32(params.batch_size);
}
