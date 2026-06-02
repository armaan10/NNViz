struct Neuron {
  pos:     vec2f,
  padding: vec2f,
  color:   vec4f,
};

struct Camera {
  position: vec2f,
  zoom:     f32,
  padding:  f32,
};

@group(0) @binding(0) var<storage, read> neurons: array<Neuron>;
@group(0) @binding(2) var<uniform>       camera:  Camera;

struct VertexOutput {
  @builtin(position)             position:       vec4<f32>,
  @location(0)                   color:          vec4<f32>,
  @location(1) @interpolate(flat) center:        vec2f,
  @location(2)                   world_position: vec2f,
};

@vertex
fn vertexMain(
  @builtin(vertex_index)   vertexIndex:   u32,
  @builtin(instance_index) instanceIndex: u32
) -> VertexOutput {

  var quad = array<vec2f, 6>(
    vec2f(-0.02, -0.02), vec2f(-0.02,  0.02), vec2f( 0.02,  0.02),
    vec2f( 0.02,  0.02), vec2f( 0.02, -0.02), vec2f(-0.02, -0.02)
  );

  var out: VertexOutput;
  let worldPos = quad[vertexIndex] + neurons[instanceIndex].pos;
  let viewPos  = (worldPos - camera.position) / camera.zoom;

  out.position       = vec4<f32>(viewPos, 0.0, 1.0);
  out.color          = neurons[instanceIndex].color;
  out.center         = neurons[instanceIndex].pos;
  out.world_position = worldPos;
  return out;
}

@fragment
fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
  if (distance(input.world_position, input.center) > 0.02) {
    discard;
  }
  return input.color;
}
