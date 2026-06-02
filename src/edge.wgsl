struct Camera {
  position: vec2f,
  zoom:     f32,
  padding:  f32,
};
struct Neuron {
    pos: vec2f,
    padding: vec2f,
    color: vec4f,
};
struct Edge {
  start:      u32,
  end:        u32,
  weight_idx: u32,
  layer_idx:  u32,   // 0 = edges from input layer, increases toward output
};
struct AnimParams {
  time:         f32,   // seconds, wraps; drives the traveling wave
  num_layers:   f32,   // number of edge layers (= neuron layers − 1)
  show_weights: f32,   // 0 = neutral gray, 1 = orange/blue weight colors
  _pad:         f32,
};

@group(0) @binding(0) var<storage, read> neurons:    array<Neuron>;
@group(0) @binding(2) var<uniform>       camera:     Camera;
@group(0) @binding(1) var<storage, read> edges:      array<Edge>;
@group(1) @binding(0) var<storage, read> weights:    array<f32>;
@group(2) @binding(0) var<storage, read> edge_grads: array<f32>;  // normalized [0,1] gradient magnitude
@group(2) @binding(1) var<uniform>       anim:       AnimParams;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0)       color:    vec4f,
};

@vertex
fn vertexMain(@builtin(vertex_index)   vertexIndex:   u32,
              @builtin(instance_index) instanceIndex: u32) -> VertexOutput {

  let edge = edges[instanceIndex];
  var pos: vec2f;
  if (vertexIndex == 0u) {
    pos = neurons[edge.start].pos;
  } else {
    pos = neurons[edge.end].pos;
  }

  let viewPos = (pos - camera.position) / camera.zoom;

  // ── Weight color ────────────────────────────────────────────────────────
  let w   = weights[edge.weight_idx];
  let t   = w / (1.0 + abs(w));   // smooth map ℝ → (−1, 1)
  let mag = abs(t);                // 0 = zero weight, ~1 = large weight

  let hue = select(vec3f(0.00, 0.88, 1.00),   // negative → electric cyan
                   vec3f(1.00, 0.42, 0.06),   // positive → neon orange
                   t >= 0.0);
  // Brightness scales with magnitude: near-black at zero, full hue at large weights
  let rgb   = mix(vec3f(0.04, 0.03, 0.08), hue, mag);
  let alpha = clamp(mag * 0.82 + 0.10, 0.10, 0.90);

  let weight_color = vec4f(rgb, alpha);
  let neutral      = vec4f(0.40, 0.30, 0.55, 0.15);
  let base         = mix(neutral, weight_color, anim.show_weights);

  // ── Gradient traveling wave (output → input) ────────────────────────────
  // layer_f -> [0,1]: 0 = closest to input, 1 = closest to output
  let layer_f  = f32(edge.layer_idx) / max(anim.num_layers - 1.0, 1.0);
  // wave_pos travels 1→0 (output→input) once per 2 seconds
  let wave_pos = 1.0 - fract(anim.time * 0.5);
  let dist     = abs(layer_f - wave_pos);
  let wave     = exp(-dist * dist * 12.0);              // Gaussian envelope
  let grad     = edge_grads[instanceIndex];              // 0 when not yet trained
  let blend    = clamp(wave * grad * 1.6, 0.0, 0.82);

  // Magenta / hot-pink glow to distinguish from forward-pass orange/blue
  let glow_rgb = vec3f(1.0, 0.12, 0.62);
  let final_rgb   = mix(base.rgb, glow_rgb, blend);
  let final_alpha = mix(base.a,   1.0,      blend * 0.55);

  var output: VertexOutput;
  output.position = vec4f(viewPos, 0.0, 1.0);
  output.color    = vec4f(final_rgb, final_alpha);
  return output;
}

@fragment
fn fs(@location(0) color: vec4f) -> @location(0) vec4f {
  return color;
}
