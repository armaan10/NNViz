import neuronShader from './neuron.wgsl';
import edgeShader   from './edge.wgsl';

export interface NetworkConfig {
  inputSize: number;
  hiddenLayerSizes: number[];
}

interface LayerLayout {
  cx: number;
  cys: number[];
}

export class NetworkRenderer {
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private format:  GPUTextureFormat;
  private bindGroupLayout:    GPUBindGroupLayout;
  private cameraUniformBuffer: GPUBuffer;

  private neuronPipeline!:   GPURenderPipeline;
  private neuronStorageBuf!: GPUBuffer;
  private neuronCount = 0;
  private layout: LayerLayout[] = [];

  private edgePipeline!:         GPURenderPipeline;
  private edgeStorageBuf!:       GPUBuffer;
  private edgeCount = 0;
  private weightsBindGroupLayout!: GPUBindGroupLayout;
  private weightsBindGroup!:       GPUBindGroup;
  private dummyWeightsBuf!:        GPUBuffer;

  private animBindGroupLayout!: GPUBindGroupLayout;
  private animBindGroup!:       GPUBindGroup;
  private gradBuf!:             GPUBuffer;
  private animParamsBuf!:       GPUBuffer;
  private edgesRaw!:            Uint32Array;
  private networkInputSize = 0;
  private numEdgeLayers = 1;
  private showWeights = 0.0;

  private bindGroup!: GPUBindGroup;

  constructor(
    device: GPUDevice,
    context: GPUCanvasContext,
    format: GPUTextureFormat,
    bindGroupLayout: GPUBindGroupLayout,
    cameraUniformBuffer: GPUBuffer,
  ) {
    this.device              = device;
    this.context             = context;
    this.format              = format;
    this.bindGroupLayout     = bindGroupLayout;
    this.cameraUniformBuffer = cameraUniformBuffer;
    this.buildPipelines();
  }

  // ── Pipeline setup ────────────────────────────────────────────────────────

  private buildPipelines() {
    const sharedLayout = this.device.createPipelineLayout({
      bindGroupLayouts: [this.bindGroupLayout],
    });

    const blend: GPUBlendState = {
      color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
      alpha: { srcFactor: 'one',       dstFactor: 'one-minus-src-alpha', operation: 'add' },
    };

    // Neuron pipeline uses only @group(0)
    const neuronModule = this.device.createShaderModule({ code: neuronShader });
    this.neuronPipeline = this.device.createRenderPipeline({
      layout: sharedLayout,
      vertex:   { module: neuronModule, entryPoint: 'vertexMain',   buffers: [] },
      fragment: { module: neuronModule, entryPoint: 'fragmentMain',
                  targets: [{ format: this.format, blend }] },
      primitive: { topology: 'triangle-list' },
    });

    // Edge pipeline uses @group(0) + @group(1) (weights) + @group(2) (gradients + anim)
    this.weightsBindGroupLayout = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });
    this.animBindGroupLayout = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
      ],
    });
    const edgeLayout = this.device.createPipelineLayout({
      bindGroupLayouts: [this.bindGroupLayout, this.weightsBindGroupLayout, this.animBindGroupLayout],
    });

    // Dummy buffers until buildNetwork is called
    this.dummyWeightsBuf = this.device.createBuffer({
      size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.weightsBindGroup = this.device.createBindGroup({
      layout:  this.weightsBindGroupLayout,
      entries: [{ binding: 0, resource: { buffer: this.dummyWeightsBuf } }],
    });
    this.gradBuf = this.device.createBuffer({
      size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.animParamsBuf = this.device.createBuffer({
      size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.animBindGroup = this.device.createBindGroup({
      layout: this.animBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.gradBuf } },
        { binding: 1, resource: { buffer: this.animParamsBuf } },
      ],
    });

    const edgeModule = this.device.createShaderModule({ code: edgeShader });
    this.edgePipeline = this.device.createRenderPipeline({
      layout: edgeLayout,
      vertex:   { module: edgeModule, entryPoint: 'vertexMain', buffers: [] },
      fragment: { module: edgeModule, entryPoint: 'fs',
                  targets: [{ format: this.format, blend }] },
      primitive: { topology: 'line-list' },
    });
  }

  // ── Public ────────────────────────────────────────────────────────────────

  buildNetwork(config: NetworkConfig) {
    this.networkInputSize = config.inputSize;
    this.showWeights = 0.0;
    this.layout = this.computeLayout(config);
    this.uploadNeurons(this.layout);
    this.uploadEdges(this.layout);
    this.rebuildBindGroup();
  }

  // Call after creating ForwardPass so edges can look up their weight by index.
  setWeightsBuf(buf: GPUBuffer, weightOffsets: number[]) {
    this.uploadEdges(this.layout, weightOffsets);
    this.rebuildBindGroup();
    this.weightsBindGroup = this.device.createBindGroup({
      layout:  this.weightsBindGroupLayout,
      entries: [{ binding: 0, resource: { buffer: buf } }],
    });
  }

  // Color neurons by per-batch mean activation (brightness) and variance (yellow shift).
  // Both arrays are indexed the same as the single-sample activation buffer.
  updateActivationsBatch(mean: Float32Array, variance: Float32Array) {
    const data = new Float32Array(this.neuronCount * 8);
    let fi = 0, actOffset = 0;

    this.layout.forEach(layer => {
      let maxMean = 0, maxVar = 0;
      for (let i = 0; i < layer.cys.length; i++) {
        maxMean = Math.max(maxMean, mean[actOffset + i]);
        maxVar  = Math.max(maxVar,  variance[actOffset + i]);
      }

      layer.cys.forEach((cy, i) => {
        const tm = maxMean > 0 ? mean[actOffset + i]     / maxMean : 0;
        const tv = maxVar  > 0 ? variance[actOffset + i] / maxVar  : 0;

        // Mean  → green brightness
        // Variance → cyan shift (adds blue, reduces green) — discriminative neurons
        const r = Math.min(0.05 + tm * 0.06,              1.0);
        const g = Math.min(0.10 + tm * 0.82 - tv * 0.25, 1.0);
        const b = Math.min(0.10 + tm * 0.18 + tv * 0.72, 1.0);

        data[fi++] = layer.cx; data[fi++] = cy;
        data[fi++] = 0;        data[fi++] = 0;
        data[fi++] = r;        data[fi++] = g;
        data[fi++] = b;        data[fi++] = 1.0;
      });
      actOffset += layer.cys.length;
    });

    this.device.queue.writeBuffer(this.neuronStorageBuf, 0, data);
  }

  // Single-sample coloring (used during per-sample inspection)
  updateActivations(activations: Float32Array) {
    const data = new Float32Array(this.neuronCount * 8);
    let fi = 0, actOffset = 0;

    this.layout.forEach(layer => {
      let maxAct = 0;
      for (let i = 0; i < layer.cys.length; i++) {
        maxAct = Math.max(maxAct, activations[actOffset + i]);
      }
      layer.cys.forEach((cy, i) => {
        const t = maxAct > 0 ? activations[actOffset + i] / maxAct : 0;
        data[fi++] = layer.cx; data[fi++] = cy;
        data[fi++] = 0;        data[fi++] = 0;
        data[fi++] = 0.10 + t * 0.05;
        data[fi++] = 0.12 + t * 0.83;
        data[fi++] = 0.16 + t * 0.19;
        data[fi++] = 1.0;
      });
      actOffset += layer.cys.length;
    });

    this.device.queue.writeBuffer(this.neuronStorageBuf, 0, data);
  }

  // ── Layout ────────────────────────────────────────────────────────────────

  private computeLayout(config: NetworkConfig): LayerLayout[] {
    const allSizes = [config.inputSize, ...config.hiddenLayerSizes, 1];
    const n = allSizes.length;
    const xPad  = 0.12;
    const xStep = (2.0 - 2 * xPad) / (n - 1);

    return allSizes.map((size, li) => {
      const cx    = -1.0 + xPad + li * xStep;
      const yPad  = 0.12;
      const totalH = 2.0 - 2 * yPad;
      const cys: number[] = [];
      if (size === 1) {
        cys.push(0);
      } else {
        const yStep = totalH / (size - 1);
        for (let i = 0; i < size; i++) cys.push(1.0 - yPad - i * yStep);
      }
      return { cx, cys };
    });
  }

  // ── Upload ────────────────────────────────────────────────────────────────

  private uploadNeurons(layout: LayerLayout[]) {
    let total = 0;
    layout.forEach(l => total += l.cys.length);

    const data = new Float32Array(total * 8);
    let idx = 0;
    const last = layout.length - 1;

    layout.forEach((layer, li) => {
      let r: number, g: number, b: number;
      if      (li === 0)    { r = 0.00; g = 0.85; b = 1.00; }  // electric cyan
      else if (li === last) { r = 1.00; g = 0.08; b = 0.58; }  // hot pink
      else                  { r = 0.10; g = 1.00; b = 0.45; }  // neon green

      layer.cys.forEach(cy => {
        data[idx++] = layer.cx; data[idx++] = cy;
        data[idx++] = 0;        data[idx++] = 0;
        data[idx++] = r;        data[idx++] = g;
        data[idx++] = b;        data[idx++] = 1.0;
      });
    });

    this.neuronStorageBuf = this.createBuffer(data, GPUBufferUsage.STORAGE);
    this.neuronCount = total;
  }

  // weightOffsets[li] = ForwardPass.layerWeightOffsets[li]; if omitted, weight_idx = 0.
  private uploadEdges(layout: LayerLayout[], weightOffsets?: number[]) {
    let edgeCount = 0;
    for (let li = 0; li < layout.length - 1; li++) {
      edgeCount += layout[li].cys.length * layout[li + 1].cys.length;
    }

    // Edge struct: start(u32) + end(u32) + weight_idx(u32) + layer_idx(u32) = 16 bytes
    const data = new Uint32Array(edgeCount * 4);
    let idx = 0;

    const baseIndices: number[] = [];
    let neuronOffset = 0;
    for (const layer of layout) { baseIndices.push(neuronOffset); neuronOffset += layer.cys.length; }

    for (let li = 0; li < layout.length - 1; li++) {
      const aCount = layout[li].cys.length;
      const bCount = layout[li + 1].cys.length;
      for (let a = 0; a < aCount; a++) {
        for (let b = 0; b < bCount; b++) {
          data[idx++] = baseIndices[li] + a;
          data[idx++] = baseIndices[li + 1] + b;
          data[idx++] = weightOffsets ? weightOffsets[li] + a * bCount + b : 0;
          data[idx++] = li;   // layer_idx: 0 = edges from input, increases toward output
        }
      }
    }

    this.edgesRaw  = data;
    this.edgeCount = edgeCount;
    this.numEdgeLayers = Math.max(layout.length - 1, 1);
    this.edgeStorageBuf = this.createBuffer(data, GPUBufferUsage.STORAGE);

    // Gradient buffer: one f32 per edge (normalized magnitude), initially zero
    this.gradBuf = this.createBuffer(new Float32Array(edgeCount), GPUBufferUsage.STORAGE);
    this.animBindGroup = this.device.createBindGroup({
      layout: this.animBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.gradBuf } },
        { binding: 1, resource: { buffer: this.animParamsBuf } },
      ],
    });
  }

  private rebuildBindGroup() {
    this.bindGroup = this.device.createBindGroup({
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.neuronStorageBuf } },
        { binding: 1, resource: { buffer: this.edgeStorageBuf } },
        { binding: 2, resource: { buffer: this.cameraUniformBuffer } },
      ],
    });
  }

  setShowWeights(show: boolean) { this.showWeights = show ? 1.0 : 0.0; }

  clearEdgeGradients() {
    if (this.edgeCount > 0)
      this.device.queue.writeBuffer(this.gradBuf, 0, new Float32Array(this.edgeCount));
  }

  // Compute per-edge gradient magnitude from the delta buffer and normalize.
  // deltas[k] = gradient for the neuron at activation index (inputSize + k).
  updateEdgeGradients(deltas: Float32Array) {
    if (this.edgeCount === 0) return;
    const grads = new Float32Array(this.edgeCount);
    for (let i = 0; i < this.edgeCount; i++) {
      const endNeuron = this.edgesRaw[i * 4 + 1];
      //adjustment for delta buf array
      const di = endNeuron - this.networkInputSize;
      // Power compression: earlier-layer deltas are 10–20× smaller than the output
      // delta after backprop through ReLU, so without this they normalize to ~0 and
      // produce no visible glow.
      if (di >= 0 && di < deltas.length) {
        const raw = Math.abs(deltas[di]);
        grads[i] = raw > 1e-3 ? Math.pow(raw, 0.35) : 0.0;
      }
    }
    let maxG = 0;
    for (let i = 0; i < grads.length; i++) maxG = Math.max(maxG, grads[i]);
    if (maxG > 0) for (let i = 0; i < grads.length; i++) grads[i] /= maxG;
    this.device.queue.writeBuffer(this.gradBuf, 0, grads);
  }

  // ── Render ────────────────────────────────────────────────────────────────

  render() {
    // Keep animation time ticking so the gradient wave moves continuously
    const t = (performance.now() / 1000.0) % 1000.0;
    this.device.queue.writeBuffer(
      this.animParamsBuf, 0,
      new Float32Array([t, this.numEdgeLayers, this.showWeights, 0]),
    );

    const tex  = this.context.getCurrentTexture();
    const view = tex.createView();
    const enc  = this.device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view, clearValue: { r: 0.04, g: 0.03, b: 0.08, a: 1.0 },
                           loadOp: 'clear', storeOp: 'store' }],
    });

    pass.setBindGroup(0, this.bindGroup);

    if (this.edgeCount > 0) {
      pass.setPipeline(this.edgePipeline);
      pass.setBindGroup(1, this.weightsBindGroup);
      pass.setBindGroup(2, this.animBindGroup);
      pass.draw(2, this.edgeCount);
    }

    if (this.neuronCount > 0) {
      pass.setPipeline(this.neuronPipeline);
      pass.draw(6, this.neuronCount);
    }

    pass.end();
    this.device.queue.submit([enc.finish()]);
  }

  // ── Helpers ───────────────────────────────────────────────────────────────

  private createBuffer(data: Float32Array | Uint32Array, usage: GPUBufferUsageFlags): GPUBuffer {
    const size = Math.max(data.byteLength, 32);
    const buf  = this.device.createBuffer({ size, usage: usage | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(buf, 0, data.buffer as ArrayBuffer, data.byteOffset, data.byteLength);
    return buf;
  }
}
